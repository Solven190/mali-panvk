/*
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "panvk_android.h"

#include "panvk_device.h"
#include "panvk_image.h"
#include "panvk_entrypoints.h"
#include "panvk_physical_device.h"

#include "drm-uapi/drm_fourcc.h"
#include "kmod/kbase_kmod.h"

#include <errno.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#include "util/log.h"
#include "util/ralloc.h"
#include "vk_format.h"
#include "vndk/hardware_buffer.h"
#include "vulkan/vk_android_native_buffer.h"

#include "vk_alloc.h"
#include "vk_android.h"
#include "vk_common_entrypoints.h"
#include "vk_device_memory.h"
#include "vk_queue.h"
#include "vk_util.h"

/* Swapchain diagnostic log. */
void
panvk_diag_log(const char *fmt, ...)
{
   char buf[1024];
   va_list ap;
   va_start(ap, fmt);
   vsnprintf(buf, sizeof(buf), fmt, ap);
   va_end(ap);

   mesa_logi("panvk_diag: %s", buf);

   static char path[512] = "/sdcard/Download/panvk_diag.txt";
   static bool path_settled = false;
   static bool header_written = false;

   FILE *f = fopen(path, "a");
   if (!f && !path_settled) {
      path_settled = true;
      char pkg[256] = {0};
      FILE *cmd = fopen("/proc/self/cmdline", "r");
      if (cmd) {
         (void)fread(pkg, 1, sizeof(pkg) - 1, cmd);
         fclose(cmd);
      }
      if (pkg[0])
         snprintf(path, sizeof(path), "/sdcard/Android/data/%s/files/panvk_diag.txt", pkg);
      f = fopen(path, "a");
   }
   if (!f) {
      mesa_logi("panvk_diag: cannot open %s", path);
      return;
   }
   if (!header_written) {
      header_written = true;
      fprintf(f, "panvk_diag: swapchain diagnostic (one line per image)\n");
   }
   fprintf(f, "%s\n", buf);
   fclose(f);
}

/* Diagnostic: ralloc corruption */
#define PANVK_DIAG_MAX_WATCHED 128
#define PANVK_DIAG_MAX_MAPS    256

struct panvk_diag_watched {
   void *root;
   void *last_add_child;
   const void *last_add_caller;
   void *last_unlink_block;
   const void *last_unlink_caller;
   unsigned add_count;
   unsigned unlink_count;
};

struct panvk_diag_map {
   uintptr_t start;
   uintptr_t end;
   bool heap_like;
};

static struct panvk_diag_watched diag_watched[PANVK_DIAG_MAX_WATCHED];
static unsigned diag_watched_count = 0;
static struct panvk_diag_map diag_maps[PANVK_DIAG_MAX_MAPS];
static unsigned diag_map_count = 0;
static bool diag_maps_loaded = false;
static bool diag_maps_failed = false;
static simple_mtx_t diag_ralloc_lock = SIMPLE_MTX_INITIALIZER;
static unsigned diag_clean_roots = 0;

static void
panvk_diag_load_maps(void)
{
   FILE *f = fopen("/proc/self/maps", "r");
   if (!f) {
      diag_maps_failed = true;
      return;
   }

   char line[512];
   diag_map_count = 0;
   while (fgets(line, sizeof(line), f) &&
          diag_map_count < PANVK_DIAG_MAX_MAPS) {
      unsigned long start, end;
      int path_off = 0;
      if (sscanf(line, "%lx-%lx %*s %*s %*s %*s %n", &start, &end,
                 &path_off) < 2)
         continue;

      const char *path = line + path_off;
      while (*path == ' ' || *path == '\t')
         path++;

      bool heap_like = false;
      if (*path == '\0' || *path == '\n')
         heap_like = true;
      else if (strncmp(path, "[heap]", 6) == 0)
         heap_like = true;

      diag_maps[diag_map_count].start = (uintptr_t)start;
      diag_maps[diag_map_count].end = (uintptr_t)end;
      diag_maps[diag_map_count].heap_like = heap_like;
      diag_map_count++;
   }
   fclose(f);
   diag_maps_loaded = true;
}

static bool
panvk_diag_ptr_is_heap_locked(const void *p)
{
   uintptr_t addr = (uintptr_t)p;
   bool found = false;
   bool heap_like = false;

   if (!diag_maps_loaded && !diag_maps_failed)
      panvk_diag_load_maps();

   for (unsigned i = 0; i < diag_map_count; i++) {
      if (addr >= diag_maps[i].start && addr < diag_maps[i].end) {
         found = true;
         heap_like = diag_maps[i].heap_like;
         break;
      }
   }

   if (!found && diag_maps_loaded) {
      panvk_diag_load_maps();
      for (unsigned i = 0; i < diag_map_count; i++) {
         if (addr >= diag_maps[i].start && addr < diag_maps[i].end) {
            found = true;
            heap_like = diag_maps[i].heap_like;
            break;
         }
      }
   }

   if (diag_maps_failed)
      return true;

   return found && heap_like;
}

static void
panvk_ralloc_diag(enum ralloc_diag_op op, void *ptr, void *child,
                  size_t size, const void *caller)
{
   if (op == RALLOC_DIAG_ALLOC) {
      if (size != 808)
         return;

      simple_mtx_lock(&diag_ralloc_lock);
      bool present = false;
      for (unsigned i = 0; i < diag_watched_count; i++) {
         if (diag_watched[i].root == ptr) {
            present = true;
            break;
         }
      }
      if (!present && diag_watched_count < PANVK_DIAG_MAX_WATCHED) {
         struct panvk_diag_watched *w =
            &diag_watched[diag_watched_count++];
         memset(w, 0, sizeof(*w));
         w->root = ptr;
         w->last_add_caller = caller;
      }
      simple_mtx_unlock(&diag_ralloc_lock);
      return;
   }

   if (op == RALLOC_DIAG_ADD) {
      bool corrupt = false;
      simple_mtx_lock(&diag_ralloc_lock);
      for (unsigned i = 0; i < diag_watched_count; i++) {
         if (diag_watched[i].root == ptr) {
            diag_watched[i].add_count++;
            diag_watched[i].last_add_child = child;
            diag_watched[i].last_add_caller = caller;
            if (child != NULL && !panvk_diag_ptr_is_heap_locked(child))
               corrupt = true;
            break;
         }
      }
      simple_mtx_unlock(&diag_ralloc_lock);

      if (corrupt)
         panvk_diag_log("ralloc: assert fired add root=%p child=%p caller=%p",
                        ptr, child, caller);
      return;
   }

   if (op == RALLOC_DIAG_UNLINK) {
      simple_mtx_lock(&diag_ralloc_lock);
      for (unsigned i = 0; i < diag_watched_count; i++) {
         if (diag_watched[i].root == child) {
            diag_watched[i].unlink_count++;
            diag_watched[i].last_unlink_block = ptr;
            diag_watched[i].last_unlink_caller = caller;
            break;
         }
      }
      simple_mtx_unlock(&diag_ralloc_lock);
      return;
   }

   if (op == RALLOC_DIAG_FREE) {
      struct panvk_diag_watched w;
      bool watched = false;
      bool corrupt = false;
      unsigned clean = 0;

      simple_mtx_lock(&diag_ralloc_lock);
      for (unsigned i = 0; i < diag_watched_count; i++) {
         if (diag_watched[i].root == ptr) {
            w = diag_watched[i];
            diag_watched[i] = diag_watched[--diag_watched_count];
            watched = true;
            break;
         }
      }
      if (watched && child != NULL)
         corrupt = !panvk_diag_ptr_is_heap_locked(child);
      if (watched && !corrupt)
         clean = ++diag_clean_roots;
      simple_mtx_unlock(&diag_ralloc_lock);

      if (!watched)
         return;

      if (corrupt) {
         panvk_diag_log("ralloc: assert fired free root=%p child=%p caller=%p last_add=%p last_add_caller=%p last_unlink=%p last_unlink_caller=%p adds=%u unlinks=%u",
                        ptr, child, caller, w.last_add_child,
                        w.last_add_caller, w.last_unlink_block,
                        w.last_unlink_caller, w.add_count, w.unlink_count);
      } else if (clean == 1 || clean % 50 == 0) {
         panvk_diag_log("ralloc: assert not fired (%u clean roots freed)",
                        clean);
      }
      return;
   }
}

void
panvk_ralloc_diag_init(void)
{
   static bool done = false;

   if (done)
      return;

   done = true;
   ralloc_diag_set_hook(panvk_ralloc_diag);
   panvk_diag_log("ralloc: diag on (watching 808-byte roots)");
}

/* Log the ANB import's COHERENT_SYSTEM grant once, to the diagnostic file. */
static void
panvk_android_log_anb_coherent(struct panvk_device *dev)
{
   static bool logged = false;

   if (logged || !pan_kmod_dev_is_kbase(dev->kmod.dev))
      return;

   logged = true;
   panvk_diag_log("anb: COHERENT_SYSTEM %s",
                  kbase_kmod_anb_coherent_granted(dev->kmod.dev) ? "granted" : "not granted");
}

bool
panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo)
{
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_NATIVE_BUFFER_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR: {
         const VkImageSwapchainCreateInfoKHR *swapchain_info = ext;
         if (swapchain_info->swapchain != VK_NULL_HANDLE)
            return true;
         break;
      }
      case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: {
         const VkExternalMemoryImageCreateInfo *external_info = ext;
         if (external_info->handleTypes &
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID)
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

static inline uint32_t
panvk_android_get_fd_mem_type_bits(VkDevice dev_handle, int dma_buf_fd)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);

   VkMemoryFdPropertiesKHR fd_props = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
   };
   VkResult result = dev->dispatch_table.GetMemoryFdPropertiesKHR(
      dev_handle, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dma_buf_fd,
      &fd_props);
   return result == VK_SUCCESS ? fd_props.memoryTypeBits : 0;
}

static VkResult
panvk_android_get_image_mem_reqs(VkDevice dev_handle, VkImage img_handle,
                                 int dma_buf_fd,
                                 VkMemoryRequirements *out_mem_reqs)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);
   VkMemoryRequirements mem_reqs;

   dev->dispatch_table.GetImageMemoryRequirements(dev_handle, img_handle,
                                                  &mem_reqs);

   const uint32_t fd_mem_type_bits =
      panvk_android_get_fd_mem_type_bits(dev_handle, dma_buf_fd);

   if (!(mem_reqs.memoryTypeBits & fd_mem_type_bits)) {
      return panvk_errorf(dev_handle, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "No compatible mem type: img req (%u), fd req (%u)",
                          mem_reqs.memoryTypeBits, fd_mem_type_bits);
   }

   mem_reqs.memoryTypeBits &= fd_mem_type_bits;
   *out_mem_reqs = mem_reqs;

   return VK_SUCCESS;
}

static VkResult
panvk_android_get_buffer_mem_reqs(VkDevice dev_handle, VkBuffer buf_handle,
                                  int dma_buf_fd,
                                  VkMemoryRequirements *out_mem_reqs)
{
   VK_FROM_HANDLE(vk_device, dev, dev_handle);
   VkMemoryRequirements mem_reqs;

   dev->dispatch_table.GetBufferMemoryRequirements(dev_handle, buf_handle,
                                                   &mem_reqs);

   const uint32_t fd_mem_type_bits =
      panvk_android_get_fd_mem_type_bits(dev_handle, dma_buf_fd);

   if (!(mem_reqs.memoryTypeBits & fd_mem_type_bits)) {
      return panvk_errorf(dev_handle, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "No compatible mem type: buf req (%u), fd req (%u)",
                          mem_reqs.memoryTypeBits, fd_mem_type_bits);
   }

   mem_reqs.memoryTypeBits &= fd_mem_type_bits;
   *out_mem_reqs = mem_reqs;

   return VK_SUCCESS;
}

static VkResult
panvk_android_anb_init(struct panvk_device *dev,
                       const VkImageCreateInfo *create_info,
                       struct panvk_image *img)
{
   VkResult result;

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PANVK_MAX_PLANES];
   assert(vk_find_struct_const(create_info->pNext, NATIVE_BUFFER_ANDROID));
   result = vk_android_get_anb_layout(create_info, &mod_info, layouts,
                                      PANVK_MAX_PLANES);
   if (result != VK_SUCCESS) {
      panvk_diag_log("anb: layout failed result=%d", result);
      return result;
   }

   const VkNativeBufferANDROID *native_buffer =
      vk_find_struct_const(create_info->pNext, NATIVE_BUFFER_ANDROID);
   panvk_diag_log("anb: format=%d extent=%ux%u usage=0x%x modifier=0x%llx planes=%u layout0 offset=%llu rowPitch=%llu halFormat=%d stride=%d grallocUsage=0x%x",
                  create_info->format, create_info->extent.width, create_info->extent.height,
                  create_info->usage, (unsigned long long)mod_info.drmFormatModifier,
                  mod_info.drmFormatModifierPlaneCount,
                  (unsigned long long)layouts[0].offset, (unsigned long long)layouts[0].rowPitch,
                  native_buffer->format, native_buffer->stride, native_buffer->usage);

   mod_info.pNext = create_info->pNext;
   const VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .pNext = &mod_info,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };

   VkImageCreateInfo local_create = *create_info;
   local_create.pNext = &external_info;
   return panvk_image_init(img, &local_create);
}

VkResult
panvk_android_create_gralloc_image(VkDevice device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkImage *pImage)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   VkResult result;

   struct panvk_image *img =
      vk_image_create(&dev->vk, pCreateInfo, pAllocator, sizeof(*img));
   if (!img)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (!vk_image_is_android_native_buffer(&img->vk)) {
      result = vk_android_init_deferred_image(&dev->vk, &img->vk, pCreateInfo,
                                              pAllocator);
      if (result != VK_SUCCESS) {
         vk_image_destroy(&dev->vk, pAllocator, &img->vk);
         return panvk_error(device, result);
      }

      *pImage = panvk_image_to_handle(img);
      return VK_SUCCESS;
   }

   VkImageCreateInfo create_info = *pCreateInfo;
   create_info.tiling = img->vk.tiling =
      VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;

   result = panvk_android_anb_init(dev, &create_info, img);
   if (result != VK_SUCCESS) {
      vk_image_destroy(&dev->vk, pAllocator, &img->vk);
      return panvk_error(device, result);
   }

   VkImage img_handle = panvk_image_to_handle(img);
   result = vk_android_import_anb(&dev->vk, &create_info, pAllocator, &img->vk);
   if (result != VK_SUCCESS) {
      dev->vk.dispatch_table.DestroyImage(device, img_handle, pAllocator);
      return panvk_error(device, result);
   }

   panvk_android_log_anb_coherent(dev);

   *pImage = img_handle;

   return VK_SUCCESS;
}

VkResult
panvk_android_get_wsi_memory(struct panvk_device *dev,
                             const VkBindImageMemoryInfo *bind_info,
                             VkDeviceMemory *out_mem_handle)
{
   VK_FROM_HANDLE(panvk_image, img, bind_info->image);
   VkImageCreateInfo *create_info = img->vk.android_deferred_create_info;
   VkResult result;

   assert(create_info);

   const VkNativeBufferANDROID *anb =
      vk_find_struct_const(bind_info->pNext, NATIVE_BUFFER_ANDROID);

   /* Inject ANB into the deferred pNext chain to leverage the existing common
    * Android helper vk_android_get_anb_layout, which could be refactored to
    * take ANB directly instead.
    */
   VkNativeBufferANDROID local_anb = *anb;
   local_anb.pNext = create_info->pNext;
   create_info->pNext = &local_anb;
   result = panvk_android_anb_init(dev, create_info, img);
   if (result != VK_SUCCESS)
      return result;

   result =
      vk_android_import_anb_memory(&dev->vk, &img->vk, anb, &dev->vk.alloc);
   if (result != VK_SUCCESS)
      return result;

   panvk_android_log_anb_coherent(dev);

   *out_mem_handle = img->vk.anb_memory;

   return VK_SUCCESS;
}

static VkResult
panvk_android_ahb_image_init(struct AHardwareBuffer *ahb,
                             struct panvk_image *img)
{
   VkResult result;

   assert(img->vk.android_deferred_create_info);

   VkImageDrmFormatModifierExplicitCreateInfoEXT mod_info;
   VkSubresourceLayout layouts[PANVK_MAX_PLANES];
   result =
      vk_android_get_ahb_layout(ahb, &mod_info, layouts, PANVK_MAX_PLANES);
   if (result != VK_SUCCESS) {
      panvk_diag_log("ahb: layout failed result=%d", result);
      return result;
   }
   AHardwareBuffer_Desc desc;
   AHardwareBuffer_describe(ahb, &desc);
   panvk_diag_log("ahb: format=%d extent=%ux%u usage=0x%llx modifier=0x%llx planes=%u layout0 offset=%llu rowPitch=%llu stride=%u",
                  desc.format, desc.width, desc.height,
                  (unsigned long long)desc.usage, (unsigned long long)mod_info.drmFormatModifier,
                  mod_info.drmFormatModifierPlaneCount,
                  (unsigned long long)layouts[0].offset, (unsigned long long)layouts[0].rowPitch,
                  desc.stride);
   __vk_append_struct(img->vk.android_deferred_create_info, &mod_info);

   VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   __vk_append_struct(img->vk.android_deferred_create_info, &external_info);

   result = panvk_image_init(img, img->vk.android_deferred_create_info);
   if (result != VK_SUCCESS)
      return result;

   return VK_SUCCESS;
}

static VkResult
panvk_android_import_ahb_memory(VkDevice device,
                                const VkMemoryAllocateInfo *pAllocateInfo,
                                struct AHardwareBuffer *ahb,
                                const VkAllocationCallbacks *pAllocator,
                                VkDeviceMemory *pMemory)
{
   VK_FROM_HANDLE(vk_device, dev, device);
   int dma_buf_fd = vk_android_ahb_dma_buf_fd(ahb);
   VkResult result;

   VkImage img_handle = VK_NULL_HANDLE;
   VkBuffer buf_handle = VK_NULL_HANDLE;
   VkMemoryRequirements mem_reqs;

   /* Fix allocationSize and memoryTypeIndex. */
   const VkMemoryDedicatedAllocateInfo *dedicated_info = vk_find_struct_const(
      pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
   if (dedicated_info && dedicated_info->image != VK_NULL_HANDLE) {
      img_handle = dedicated_info->image;
      VK_FROM_HANDLE(panvk_image, img, img_handle);
      result = panvk_android_ahb_image_init(ahb, img);
      if (result == VK_SUCCESS) {
         result = panvk_android_get_image_mem_reqs(device, img_handle,
                                                   dma_buf_fd, &mem_reqs);
      }
   } else if (dedicated_info && dedicated_info->buffer != VK_NULL_HANDLE) {
      buf_handle = dedicated_info->buffer;
      result = panvk_android_get_buffer_mem_reqs(device, buf_handle, dma_buf_fd,
                                                 &mem_reqs);
      if (result == VK_SUCCESS &&
          pAllocateInfo->allocationSize > mem_reqs.size) {
         /* For AHB VkBuffer import, the allocationSize comes from the raw
          * external AHB props query and it can be larger than the underlying
          * buffer memory requirement. So we must respect the allocationSize
          * for the actual mem import to support mapping the whole AHB size,
          * and the dedicated buffer info has to be stripped to obey the spec.
          */
         mem_reqs.size = pAllocateInfo->allocationSize;
         buf_handle = VK_NULL_HANDLE;
      }
   } else {
      mem_reqs.size = pAllocateInfo->allocationSize;
      mem_reqs.memoryTypeBits =
         panvk_android_get_fd_mem_type_bits(device, dma_buf_fd);
      result = mem_reqs.memoryTypeBits ? VK_SUCCESS
                                       : VK_ERROR_INVALID_EXTERNAL_HANDLE;
   }
   if (result != VK_SUCCESS)
      return result;

   /* Override to a compatible memory type if needed. */
   uint32_t mem_type_index = pAllocateInfo->memoryTypeIndex;
   if (!((1 << mem_type_index) & mem_reqs.memoryTypeBits))
      mem_type_index = ffs(mem_reqs.memoryTypeBits) - 1;

   int dup_fd = os_dupfd_cloexec(dma_buf_fd);
   if (dup_fd < 0) {
      return (errno == EMFILE) ? VK_ERROR_TOO_MANY_OBJECTS
                               : VK_ERROR_OUT_OF_HOST_MEMORY;
   }

   /* Always chain dedicated info for simplicity, since the spec allows both
    * image and buffer to be VK_NULL_HANDLE.
    */
   const VkMemoryDedicatedAllocateInfo local_dedicated_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = img_handle,
      .buffer = buf_handle,
   };
   const VkImportMemoryFdInfoKHR fd_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .pNext = &local_dedicated_info,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = dup_fd,
   };
   const VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &fd_info,
      .allocationSize = mem_reqs.size,
      .memoryTypeIndex = mem_type_index,
   };
   result = dev->dispatch_table.AllocateMemory(device, &alloc_info, pAllocator,
                                               pMemory);
   if (result != VK_SUCCESS)
      close(dup_fd);

   return result;
}

bool
panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   vk_foreach_struct_const(sType, ext, pAllocateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID:
         return true;
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO:
         return ((const VkExportMemoryAllocateInfo *)ext)->handleTypes ==
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
      default:
         break;
      }
   }
   return false;
}

VkResult
panvk_android_allocate_ahb_memory(VkDevice device,
                                  const VkMemoryAllocateInfo *pAllocateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDeviceMemory *pMemory)
{
   struct AHardwareBuffer *ahb;
   VkResult result;

   const VkImportAndroidHardwareBufferInfoANDROID *ahb_info =
      vk_find_struct_const(pAllocateInfo->pNext,
                           IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID);
   if (ahb_info) {
      ahb = ahb_info->buffer;
      AHardwareBuffer_acquire(ahb);
   } else {
      ahb = vk_alloc_ahardware_buffer(pAllocateInfo);
      if (!ahb)
         return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   result = panvk_android_import_ahb_memory(device, pAllocateInfo, ahb,
                                            pAllocator, pMemory);
   if (result != VK_SUCCESS) {
      AHardwareBuffer_release(ahb);
      return panvk_error(device, result);
   }

   VK_FROM_HANDLE(vk_device_memory, mem, *pMemory);
   assert(!mem->ahardware_buffer);
   mem->ahardware_buffer = ahb;

   return VK_SUCCESS;
}

/*
 * On ARM's own gralloc (the kbase stack: Exynos Mali phones), a GPU render + composer buffer
 * of screen size comes back AFBC-compressed, in a layout the allocator does not describe
 * anywhere a driver can read it. MALI_GRALLOC_USAGE_NO_AFBC, gralloc's first private usage bit,
 * makes it linear instead -- measured, as is CPU read usage, which
 * would cost more. A DRM-backed device has a different allocator and gets the common usage.
 *
 * MediaTek's allocator (Galaxy A31) ignores NO_AFBC: a render + texture buffer, which is what a
 * TextureView consumer asks for, still comes back AFBC. Asking for composer usage as well makes
 * it linear there, and Exynos stays linear with it. The same holds for the AHardwareBuffers we
 * allocate for image memory (android_ahb_image_usage): a GPU-only one comes back AFBC on
 * MediaTek, and importing it again, as Winlator-style wrappers do for swapchain images, failed.
 */
static bool
panvk_android_is_kbase(VkDevice device)
{
   VK_FROM_HANDLE(panvk_device, dev, device);
   struct panvk_physical_device *phys_dev = to_panvk_physical_device(dev->vk.physical);
   return pan_kmod_dev_is_kbase(phys_dev->kmod.dev);
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetSwapchainGrallocUsageANDROID(VkDevice device, VkFormat format,
                                      VkImageUsageFlags imageUsage, int *grallocUsage)
{
   VkResult result =
      vk_common_GetSwapchainGrallocUsageANDROID(device, format, imageUsage, grallocUsage);
   if (result == VK_SUCCESS) {
      int in_usage = *grallocUsage;
      bool kbase = panvk_android_is_kbase(device);
      if (kbase) {
         *grallocUsage |= MALI_GRALLOC_USAGE_NO_AFBC | GRALLOC_USAGE_HW_COMPOSER;
         /* MediaTek's allocator gives a render + texture + composer buffer 32x8 SPLIT
          * AFBC (usage 0xb00), which the display cannot scan out. Without the
          * texture bit the usage is 0xa00 and the allocator gives 16x16, which is
          * displayable. The swapchain image is never sampled (its Vulkan usage
          * carries no texture bit), so nothing needs HW_TEXTURE here. */
         *grallocUsage &= ~GRALLOC_USAGE_HW_TEXTURE;
      }
      panvk_diag_log("usage0: format=%d imageUsage=0x%x in=0x%x out=0x%x kbase=%d",
                     format, imageUsage, in_usage, *grallocUsage, kbase);
   } else {
      panvk_diag_log("usage0: format=%d imageUsage=0x%x result=%d",
                     format, imageUsage, result);
   }
   return result;
}

#if ANDROID_API_LEVEL >= 26
VKAPI_ATTR VkResult VKAPI_CALL
panvk_GetSwapchainGrallocUsage2ANDROID(VkDevice device, VkFormat format,
                                       VkImageUsageFlags imageUsage,
                                       VkSwapchainImageUsageFlagsANDROID swapchainImageUsage,
                                       uint64_t *grallocConsumerUsage,
                                       uint64_t *grallocProducerUsage)
{
   VkResult result = vk_common_GetSwapchainGrallocUsage2ANDROID(
      device, format, imageUsage, swapchainImageUsage, grallocConsumerUsage,
      grallocProducerUsage);
   if (result == VK_SUCCESS) {
      uint64_t in_consumer = *grallocConsumerUsage;
      uint64_t in_producer = *grallocProducerUsage;
      bool kbase = panvk_android_is_kbase(device);
      if (kbase) {
         *grallocProducerUsage |= MALI_GRALLOC_USAGE_NO_AFBC;
         *grallocConsumerUsage |= GRALLOC_USAGE_HW_COMPOSER;
         /* As above: drop the texture consumer bit so the gralloc1 usage matches
          * the gralloc0 0xa00 (render + composer, no texture) and the allocator
          * gives 16x16 instead of 32x8 SPLIT. */
         *grallocConsumerUsage &= ~GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE;
      }
      panvk_diag_log("usage2: format=%d imageUsage=0x%x swapchainUsage=0x%x consumer in=0x%llx out=0x%llx producer in=0x%llx out=0x%llx kbase=%d",
                     format, imageUsage, swapchainImageUsage,
                     (unsigned long long)in_consumer, (unsigned long long)*grallocConsumerUsage,
                     (unsigned long long)in_producer, (unsigned long long)*grallocProducerUsage,
                     kbase);
   } else {
      panvk_diag_log("usage2: format=%d imageUsage=0x%x result=%d",
                     format, imageUsage, result);
   }
   return result;
}
#endif

/*
 * The compositor hands the buffer over with a sync fd that signals once the display is done
 * reading it. vk_common imports it into the semaphore as a DRM syncobj, and kbase answers the
 * syncobj ioctls with success without doing anything, so the wait would be dropped and the GPU
 * could draw into a buffer still on screen. Every kbase submission already blocks until the GPU
 * is done, so waiting for the fd here, on the CPU, is the whole of the ordering.
 */
/* Diagnostic: last acquired ANB image */
static VkImage diag_last_anb = VK_NULL_HANDLE;

VKAPI_ATTR VkResult VKAPI_CALL
panvk_AcquireImageANDROID(VkDevice device, VkImage image, int nativeFenceFd,
                          VkSemaphore semaphore, VkFence fence)
{
   /* Diagnostic */
   diag_last_anb = image;
   panvk_diag_log("acquire: img=%p fd=%d sem=%p fence=%p",
                  (void *)image, nativeFenceFd, (void *)semaphore,
                  (void *)fence);

   if (nativeFenceFd >= 0 && panvk_android_is_kbase(device)) {
      struct pollfd pfd = {.fd = nativeFenceFd, .events = POLLIN};
      int ret;
      do {
         ret = poll(&pfd, 1, 5000);
      } while (ret < 0 && (errno == EINTR || errno == EAGAIN));
      if (ret <= 0)
         mesa_logw("panvk: the acquire fence did not signal (poll %d), drawing anyway", ret);

      /* Diagnostic */
      panvk_diag_log("acquire: img=%p poll=%d", (void *)image, ret);

      close(nativeFenceFd);
      nativeFenceFd = -1;
   }

   return vk_common_AcquireImageANDROID(device, image, nativeFenceFd, semaphore, fence);
}

/* Diagnostic: last acquired ANB image */
VkImage
panvk_diag_last_anb_image(void)
{
   return diag_last_anb;
}

/* Diagnostic: stats over a tightly packed host copy */
void
panvk_diag_image_stats(const void *data, unsigned width, unsigned height,
                       unsigned bpp, double *mean, unsigned *min,
                       unsigned *max, unsigned *nonzero)
{
   const uint8_t *bytes = (const uint8_t *)data;
   unsigned count = width * height;
   uint64_t sum = 0;
   unsigned lo = ~0u, hi = 0, nz = 0;

   for (unsigned i = 0; i < count; i++) {
      unsigned v = 0;
      for (unsigned b = 0; b < bpp; b++)
         v += bytes[i * bpp + b];
      sum += v;
      if (v < lo)
         lo = v;
      if (v > hi)
         hi = v;
      if (v != 0)
         nz++;
   }

   *mean = count ? (double)sum / count : 0.0;
   *min = count ? lo : 0;
   *max = hi;
   *nonzero = nz;
}

static bool
panvk_diag_sample_anb(VkDevice device, VkImage image, double *mean,
                      unsigned *nonzero)
{
   VK_FROM_HANDLE(panvk_image, img, image);

   if (img->vk.drm_format_mod != DRM_FORMAT_MOD_LINEAR &&
       img->vk.drm_format_mod != DRM_FORMAT_MOD_ARM_16X16_BLOCK_U_INTERLEAVED)
      return false;

   uint32_t w = img->vk.extent.width;
   uint32_t h = img->vk.extent.height;
   if (w < 64 || h < 64)
      return false;

   unsigned bpp = vk_format_get_blocksize(img->vk.format);
   if (bpp == 0)
      return false;

   void *host = malloc(64u * 64u * bpp);
   if (!host)
      return false;

   const VkImageToMemoryCopy region = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
      .pHostPointer = host,
      .memoryRowLength = 0,
      .memoryImageHeight = 0,
      .imageSubresource = {
         .aspectMask = VK_IMAGE_ASPECT_COLOR_BIT,
         .mipLevel = 0,
         .baseArrayLayer = 0,
         .layerCount = 1,
      },
      .imageOffset = {(int32_t)(w / 2 - 32), (int32_t)(h / 2 - 32), 0},
      .imageExtent = {64, 64, 1},
   };
   const VkCopyImageToMemoryInfo info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
      .srcImage = image,
      .regionCount = 1,
      .pRegions = &region,
   };

   VkResult result = panvk_CopyImageToMemory(device, &info);
   if (result != VK_SUCCESS) {
      free(host);
      return false;
   }

   unsigned min, max;
   panvk_diag_image_stats(host, 64, 64, bpp, mean, &min, &max, nonzero);
   free(host);
   return true;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_QueueSignalReleaseImageANDROID(VkQueue _queue,
                                     uint32_t waitSemaphoreCount,
                                     const VkSemaphore *pWaitSemaphores,
                                     VkImage image, int *pNativeFenceFd)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   struct vk_device *device = queue->base.device;
   VkResult result;

   result = vk_common_QueueSignalReleaseImageANDROID(
      _queue, waitSemaphoreCount, pWaitSemaphores, image, pNativeFenceFd);

   /* Diagnostic */
   static unsigned present_count = 0;
   present_count++;

   char sems[128];
   sems[0] = '\0';
   unsigned n = 0;
   for (uint32_t i = 0; i < waitSemaphoreCount && i < 4; i++) {
      n += snprintf(sems + n, sizeof(sems) - n, "%p,",
                    (void *)pWaitSemaphores[i]);
   }
   if (waitSemaphoreCount > 4)
      snprintf(sems + n, sizeof(sems) - n, "...");

   if (result != VK_SUCCESS) {
      panvk_diag_log("present: img=%p waits=%u sems=[%s] result=%d",
                     (void *)image, waitSemaphoreCount, sems, result);
      return result;
   }

   if (present_count % 30 == 0 || *pNativeFenceFd < 0) {
      double anb_mean = 0.0;
      unsigned anb_nonzero = 0;
      bool anb_ok = panvk_diag_sample_anb(vk_device_to_handle(device), image,
                                          &anb_mean, &anb_nonzero);
      panvk_diag_log("present: img=%p waits=%u sems=[%s] fd=%d anb=%s mean=%.1f nonzero=%u",
                     (void *)image, waitSemaphoreCount, sems,
                     *pNativeFenceFd, anb_ok ? "ok" : "skip", anb_mean,
                     anb_nonzero);
   } else {
      panvk_diag_log("present: img=%p waits=%u sems=[%s] fd=%d",
                     (void *)image, waitSemaphoreCount, sems,
                     *pNativeFenceFd);
   }

   return result;
}
