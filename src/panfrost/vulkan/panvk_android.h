/*
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_ANDROID_H
#define PANVK_ANDROID_H

#include <stdbool.h>

#include "util/detect_os.h"
#include "vulkan/vulkan.h"

struct panvk_device;

/* ARM gralloc's first private usage bit, and the gralloc texture/composer bits. See panvk_android.c. */
#define MALI_GRALLOC_USAGE_NO_AFBC (1u << 29)
#define GRALLOC_USAGE_HW_COMPOSER  (1u << 11)
#define GRALLOC_USAGE_HW_TEXTURE   (1u << 8)
#define GRALLOC1_CONSUMER_USAGE_GPU_TEXTURE (1ULL << 8)

#ifdef VK_USE_PLATFORM_ANDROID_KHR

bool panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo);

VkResult panvk_android_create_gralloc_image(
   VkDevice device, const VkImageCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkImage *pImage);

VkResult panvk_android_get_wsi_memory(struct panvk_device *dev,
                                      const VkBindImageMemoryInfo *bind_info,
                                      VkDeviceMemory *out_mem_handle);

bool panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo);

VkResult panvk_android_allocate_ahb_memory(
   VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
   const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMemory);

void panvk_diag_log(const char *fmt, ...);

void panvk_ralloc_diag_init(void);

void panvk_diag_image_stats(const void *data, unsigned width, unsigned height,
                            unsigned bpp, double *mean, unsigned *min,
                            unsigned *max, unsigned *nonzero);

VkImage panvk_diag_last_anb_image(void);

#else /* VK_USE_PLATFORM_ANDROID_KHR */

static inline bool
panvk_android_is_gralloc_image(const VkImageCreateInfo *pCreateInfo)
{
   return false;
}

static inline VkResult
panvk_android_create_gralloc_image(VkDevice device,
                                   const VkImageCreateInfo *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkImage *pImage)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static inline VkResult
panvk_android_get_wsi_memory(struct panvk_device *dev,
                             const VkBindImageMemoryInfo *bind_info,
                             VkDeviceMemory *out_mem_handle)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static inline bool
panvk_android_is_ahb_memory(const VkMemoryAllocateInfo *pAllocateInfo)
{
   return false;
}

static inline VkResult
panvk_android_allocate_ahb_memory(VkDevice device,
                                  const VkMemoryAllocateInfo *pAllocateInfo,
                                  const VkAllocationCallbacks *pAllocator,
                                  VkDeviceMemory *pMemory)
{
   return VK_ERROR_FEATURE_NOT_PRESENT;
}

static inline void
panvk_diag_log(const char *fmt, ...)
{
   (void)fmt;
}

#endif /* VK_USE_PLATFORM_ANDROID_KHR */

#endif /* PANVK_ANDROID_H */
