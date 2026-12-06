/*
 * Copyright © 2021 Collabora Ltd.
 *
 * Derived from tu_cmd_buffer.c which is:
 * Copyright © 2016 Red Hat.
 * Copyright © 2016 Bas Nieuwenhuizen
 * Copyright © 2015 Intel Corporation
 *
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include <stdlib.h>

#include "genxml/gen_macros.h"

#include "panvk_android.h"
#include "panvk_buffer.h"
#include "panvk_cmd_alloc.h"
#include "panvk_cmd_buffer.h"
#include "panvk_cmd_desc_state.h"
#include "panvk_cmd_draw.h"
#include "panvk_cmd_frame_shaders.h"
#include "panvk_cmd_pool.h"
#include "panvk_cmd_push_constant.h"
#include "panvk_device.h"
#include "panvk_entrypoints.h"
#include "panvk_instance.h"
#include "panvk_meta.h"
#include "panvk_physical_device.h"
#include "panvk_priv_bo.h"

#include "kmod/kbase_kmod.h"
#include "drm-uapi/drm_fourcc.h"
#include "pan_desc.h"
#include "pan_encoder.h"
#include "pan_props.h"
#include "pan_samples.h"

#include "poly/geometry.h"
#include "vk_descriptor_update_template.h"
#include "vk_format.h"

static VkResult
panvk_cmd_prepare_fragment_job(struct panvk_cmd_buffer *cmdbuf, uint64_t fbd)
{
   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   struct panvk_batch *batch = cmdbuf->cur_batch;
   struct pan_ptr job_ptr = panvk_cmd_alloc_desc(cmdbuf, FRAGMENT_JOB);

   if (!job_ptr.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, PAYLOAD, payload) {
      assert(pan_fb_bbox_is_valid(fb->tiling_area_px));
      payload.bound_min_x = fb->tiling_area_px.min_x >> MALI_TILE_SHIFT;
      payload.bound_min_y = fb->tiling_area_px.min_y >> MALI_TILE_SHIFT;
      payload.bound_max_x = fb->tiling_area_px.max_x >> MALI_TILE_SHIFT;
      payload.bound_max_y = fb->tiling_area_px.max_y >> MALI_TILE_SHIFT;

      payload.framebuffer = fbd;
   }

   pan_section_pack(job_ptr.cpu, FRAGMENT_JOB, HEADER, header) {
      header.type = MALI_JOB_TYPE_FRAGMENT;
      header.index = 1;
   }

   pan_jc_add_job(&batch->frag_jc, MALI_JOB_TYPE_FRAGMENT, false, false, 0, 0,
                  &job_ptr, false);
   util_dynarray_append(&batch->jobs, job_ptr.cpu);
   return VK_SUCCESS;
}

#if PAN_ARCH < 9
/*
 * A draw's tiler job joins the chain after the vertex jobs of the next PANVK_TILER_LAG draws:
 * V0 V1 T0 V2 T1 ... instead of V0 T0 V1 T1 .... The job manager starts the jobs of a chain in
 * order, and a tiler job waits for its vertex job, so in the plain order the GPU ran one job at
 * a time; this way a vertex job runs while the previous draw tiles. 2000 small draws on Mali-G76
 * went from 7.3 to 3.9 ms a frame (the vendor driver: 2.8-3.4). The tiler jobs stay in draw
 * order, which is what orders the draws (the rendered frames hash the same, and as
 * the vendor's). Anything else added to the chain flushes them first; keep is how many may
 * stay pending.
 */
void
panvk_per_arch(cmd_flush_pending_tilers)(struct panvk_cmd_buffer *cmdbuf, unsigned keep)
{
   const unsigned n = cmdbuf->state.pending_tiler_count;
   if (n <= keep)
      return;

   const unsigned flush = n - keep;
   for (unsigned i = 0; i < flush; i++) {
      struct panvk_pending_tiler *t = &cmdbuf->state.pending_tilers[i];
      pan_jc_add_job(&cmdbuf->cur_batch->vtc_jc, MALI_JOB_TYPE_TILER, false, false, t->dep, 0,
                     &t->job, false);
   }
   memmove(&cmdbuf->state.pending_tilers[0], &cmdbuf->state.pending_tilers[flush],
           keep * sizeof(cmdbuf->state.pending_tilers[0]));
   cmdbuf->state.pending_tiler_count = keep;
}
#endif

/* Diagnostic: sample one image (4 64x64 rectangles) */
static void
panvk_diag_sample_image(VkDevice device, VkImage image,
                        VkImageAspectFlags aspect, VkFormat fmt,
                        const char *name, unsigned batch)
{
   VK_FROM_HANDLE(panvk_image, img, image);

   if (img->vk.drm_format_mod != DRM_FORMAT_MOD_LINEAR &&
       img->vk.drm_format_mod != DRM_FORMAT_MOD_ARM_16X16_BLOCK_U_INTERLEAVED) {
      panvk_diag_log("content: batch=%u %s fmt=%d skip (afbc)", batch, name,
                     fmt);
      return;
   }

   uint32_t w = img->vk.extent.width;
   uint32_t h = img->vk.extent.height;
   if (w < 64 || h < 64) {
      panvk_diag_log("content: batch=%u %s fmt=%d skip (small %ux%u)", batch,
                     name, fmt, w, h);
      return;
   }

   unsigned bpp =
      vk_format_get_blocksize(vk_format_get_aspect_format(fmt, aspect));
   if (bpp == 0) {
      panvk_diag_log("content: batch=%u %s fmt=%d skip (bpp 0)", batch, name,
                     fmt);
      return;
   }

   void *host = malloc(4u * 64u * 64u * bpp);
   if (!host)
      return;

   const VkOffset3D offsets[4] = {
      {(int32_t)(w / 2 - 32), (int32_t)(h / 2 - 32), 0},
      {0, 0, 0},
      {(int32_t)(w - 64), 0, 0},
      {0, (int32_t)(h - 64), 0},
   };

   VkImageToMemoryCopy regions[4];
   for (unsigned i = 0; i < 4; i++) {
      regions[i] = (VkImageToMemoryCopy){
         .sType = VK_STRUCTURE_TYPE_IMAGE_TO_MEMORY_COPY,
         .pHostPointer = (uint8_t *)host + (size_t)i * 64u * 64u * bpp,
         .memoryRowLength = 0,
         .memoryImageHeight = 0,
         .imageSubresource = {
            .aspectMask = aspect,
            .mipLevel = 0,
            .baseArrayLayer = 0,
            .layerCount = 1,
         },
         .imageOffset = offsets[i],
         .imageExtent = {64, 64, 1},
      };
   }

   const VkCopyImageToMemoryInfo info = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_TO_MEMORY_INFO,
      .srcImage = image,
      .regionCount = 4,
      .pRegions = regions,
   };

   VkResult result = panvk_CopyImageToMemory(device, &info);
   if (result != VK_SUCCESS) {
      panvk_diag_log("content: batch=%u %s fmt=%d copy failed %d", batch, name,
                     fmt, result);
      free(host);
      return;
   }

   const char *labels[4] = {"c", "tl", "tr", "bl"};
   char stats[4][96];
   for (unsigned i = 0; i < 4; i++) {
      double mean;
      unsigned min, max, nonzero;
      panvk_diag_image_stats((uint8_t *)host + (size_t)i * 64u * 64u * bpp,
                             64, 64, bpp, &mean, &min, &max, &nonzero);
      snprintf(stats[i], sizeof(stats[i]), "%s mean=%.1f min=%u max=%u nz=%u",
               labels[i], mean, min, max, nonzero);
   }

   panvk_diag_log("content: batch=%u %s fmt=%d %s | %s | %s | %s", batch, name,
                  fmt, stats[0], stats[1], stats[2], stats[3]);
   free(host);
}

void
panvk_per_arch(cmd_close_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (!batch)
      return;

   assert(batch);

#if PAN_ARCH < 9
   panvk_per_arch(cmd_flush_pending_tilers)(cmdbuf, 0);
#endif

   panvk_per_arch(cmd_finish_draw_helper)(cmdbuf, batch);

   if (!batch->fb.desc.gpu && !batch->vtc_jc.first_job) {
      if (util_dynarray_num_elements(&batch->event_ops,
                                     struct panvk_cmd_event_op) == 0) {
         /* Content-less batch, let's drop it */
         vk_free(&cmdbuf->vk.pool->alloc, batch);
      } else {
         /* Batch has no jobs but is needed for synchronization, let's add a
          * NULL job so the SUBMIT ioctl doesn't choke on it.
          */
         struct pan_ptr ptr = panvk_cmd_alloc_desc(cmdbuf, JOB_HEADER);

         if (ptr.gpu) {
            util_dynarray_append(&batch->jobs, ptr.cpu);
            pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_NULL, false, false, 0,
                           0, &ptr, false);
         }

         list_addtail(&batch->node, &cmdbuf->batches);
      }
      cmdbuf->cur_batch = NULL;
#if PAN_ARCH < 10
      cmdbuf->state.gfx.xfb.last_job = 0;
#endif
      return;
   }

   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(dev->vk.physical);

   list_addtail(&batch->node, &cmdbuf->batches);

   if (batch->tlsinfo.tls.size) {
      unsigned thread_tls_alloc =
         pan_query_thread_tls_alloc(&phys_dev->kmod.dev->props);
      unsigned core_id_range =
         pan_query_core_id_range(&phys_dev->kmod.dev->props);

      unsigned size = pan_get_total_stack_size(batch->tlsinfo.tls.size,
                                               thread_tls_alloc, core_id_range);

      /* A stack per batch is a stack per vkCmdDispatch, and the stack is sized for every thread
       * slot of every core ID: 768 x 23 on the Exynos 9820's G76, so 16 KB per thread made a
       * 289 MB stack per dispatch and a few dozen dispatches ran the phone out of memory. On
       * kbase the batches share one per tiler heap, since only batches on different heaps run
       * at once. A batch with no heap yet, or a stack too large to have twice, takes the first
       * and runs alone. The DRM path can overlap one batch's fragment job with the next
       * batch's vertex jobs, so it keeps a stack each. */
      if (pan_kmod_dev_is_kbase(phys_dev->kmod.dev)) {
         const bool own =
            batch->tiler.heap_desc.gpu && size <= PANVK_KBASE_SHARED_STACK_MAX;
         const unsigned s = own ? batch->tiler_heap : 0;
         if (!own)
            batch->order |= PANVK_BATCH_WAIT_FRAG | PANVK_BATCH_HOLD_FRAG;
         if (size > cmdbuf->tls_stack[s].size) {
            cmdbuf->tls_stack[s].ptr =
               panvk_cmd_alloc_dev_mem(cmdbuf, tls, size, 4096).gpu;
            cmdbuf->tls_stack[s].size = cmdbuf->tls_stack[s].ptr ? size : 0;
         }
         batch->tlsinfo.tls.ptr = cmdbuf->tls_stack[s].ptr;
      } else {
         batch->tlsinfo.tls.ptr =
            panvk_cmd_alloc_dev_mem(cmdbuf, tls, size, 4096).gpu;
      }
   }

   if (batch->tlsinfo.wls.size) {
      assert(batch->wls_total_size);
      batch->tlsinfo.wls.ptr =
         panvk_cmd_alloc_dev_mem(cmdbuf, tls, batch->wls_total_size, 4096).gpu;
   }

   if (batch->tls.cpu)
      GENX(pan_emit_tls)(&batch->tlsinfo, batch->tls.cpu);

   if (batch->fb.desc.cpu &&
       (cmdbuf->cur_batch->vtc_jc.first_tiler ||
        cmdbuf->state.gfx.render.fb.needs_store)) {
      panvk_per_arch(cmd_select_tile_size)(cmdbuf);

      /* At this point, we should know sample count and the tile size should
       * have been calculated
       */
      const struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
      assert(render->fb.layout.sample_count > 0);
      assert(render->fb.layout.tile_size_px > 0);

      const uint8_t sample_count = render->fb.layout.sample_count;
      struct pan_fb_desc_info fbd_info = {
         .fb = &render->fb.layout,
         .load = render->fb.needs_load ? &render->fb.load :
                                         &render->fb.spill.load,
         .store = render->fb.needs_store ? &render->fb.store :
                                           &render->fb.spill.store,
         .sample_pos_array_pointer = dev->sample_positions->addr.dev +
            pan_sample_positions_offset(pan_sample_pattern(sample_count)),
         .provoking_vertex_first =
            cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO,
         .tls = &batch->tlsinfo,
         .tiler_ctx = &batch->tiler.ctx,
      };

      struct pan_fb_frame_shaders fs;
      VkResult result = panvk_per_arch(cmd_get_frame_shaders)(
         cmdbuf, &render->fb.layout, fbd_info.load,
         render->fb.needs_store ? &render->fb.resolve : NULL, &fs);
      if (result != VK_SUCCESS)
         return;

      uint32_t view_mask = cmdbuf->state.gfx.render.view_mask;
      assert(view_mask == 0 || util_bitcount(view_mask) <= batch->fb.layer_count);
      uint32_t enabled_layer_count = view_mask ?
         util_bitcount(view_mask) :
         batch->fb.layer_count;

      const bool has_zs_ext = pan_fb_has_zs(&render->fb.layout);
      for (uint32_t i = 0; i < enabled_layer_count; i++) {
         uint32_t layer_id = (view_mask != 0) ? u_bit_scan(&view_mask) : i;
         VkResult result;

         result = panvk_per_arch(cmd_prepare_tiler_context)(cmdbuf, layer_id);
         if (result != VK_SUCCESS)
            break;

         const struct pan_ptr fbd =
            pan_ptr_offset(batch->fb.desc, batch->fb.desc_stride * layer_id);
         uint64_t tagged_fbd_ptr = fbd.gpu;

         fbd_info.layer = layer_id;
         fbd_info.frame_shaders = fs;
#if PAN_ARCH < 9
         /* Valhall's frame shaders are shared by every layer. */
         fbd_info.frame_shaders.dcd_pointer += layer_id * 3 * pan_size(DRAW);
#endif


         const struct pan_fb_descs fb_descs = {
            .fbd = fbd.cpu,
            .zs_crc = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) : NULL,
            .rts = has_zs_ext ? fbd.cpu + pan_size(FRAMEBUFFER) +
                                   pan_size(ZS_CRC_EXTENSION)
                              : fbd.cpu + pan_size(FRAMEBUFFER),
         };
         tagged_fbd_ptr |= GENX(pan_emit_fb_desc)(&fbd_info, &fb_descs);

         result = panvk_cmd_prepare_fragment_job(cmdbuf, tagged_fbd_ptr);
         if (result != VK_SUCCESS)
            break;
      }

      /* We've now done the load.  Everything from now on should spill */
      cmdbuf->state.gfx.render.fb.needs_load = false;
   }

   if (batch->frag_jc.first_job) {
      struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, CACHE_FLUSH_JOB);
      if (job.gpu) {
         pan_section_pack(job.cpu, CACHE_FLUSH_JOB, PAYLOAD, cfg) {
            cfg.clean_shader_core_ls = true;
            cfg.invalidate_shader_core_ls = true;
            cfg.invalidate_shader_core_other = true;
            cfg.job_manager_clean = true;
            cfg.job_manager_invalidate = true;
            cfg.tiler_clean = true;
            cfg.tiler_invalidate = false;
            cfg.l2_clean = true;
            cfg.l2_invalidate = true;
         }

         util_dynarray_append(&batch->jobs, job.cpu);
         pan_jc_add_job(&batch->frag_jc, MALI_JOB_TYPE_CACHE_FLUSH, true, true, 0, 0,
                        &job, false);
         {
            static bool logged_anb = false;
            static bool logged_scene = false;

            if (!logged_anb || !logged_scene) {
               bool is_anb = false;

               for (unsigned i = 0; i < batch->fb.bo_count; i++) {
                  if (batch->fb.bos[i]->flags & PAN_KMOD_BO_FLAG_ANB) {
                     is_anb = true;
                     break;
                  }
               }

               if (is_anb && !logged_anb) {
                  logged_anb = true;
                  panvk_diag_log("flush: cache flush emitted (anb)");
               } else if (!is_anb && !logged_scene) {
                  logged_scene = true;
                  panvk_diag_log("flush: cache flush emitted (scene)");
               }
            }
         }
      }
   }

   if (!batch->frag_jc.first_job && batch->vtc_jc.first_job) {
      struct pan_ptr job = panvk_cmd_alloc_desc(cmdbuf, CACHE_FLUSH_JOB);
      if (job.gpu) {
         pan_section_pack(job.cpu, CACHE_FLUSH_JOB, PAYLOAD, cfg) {
            cfg.clean_shader_core_ls = true;
            cfg.invalidate_shader_core_ls = true;
            cfg.invalidate_shader_core_other = true;
            cfg.job_manager_clean = true;
            cfg.job_manager_invalidate = true;
            cfg.tiler_clean = true;
            cfg.tiler_invalidate = false;
            cfg.l2_clean = true;
            cfg.l2_invalidate = true;
         }

         util_dynarray_append(&batch->jobs, job.cpu);
         pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_CACHE_FLUSH, true, true, 0, 0,
                        &job, false);
         {
            static bool logged = false;
            static unsigned flush_count = 0;

            if (!logged) {
               logged = true;
               panvk_diag_log("flush: cache flush emitted (compute)");
            }
            if (++flush_count % 600 == 0)
               panvk_diag_log("flush: compute flush count=%u", flush_count);
         }
      }
   }

   {
      static bool logged = false;

      if (!logged) {
         const struct panvk_rendering_state *render =
            &cmdbuf->state.gfx.render;
         const struct vk_depth_stencil_state *ds =
            &cmdbuf->vk.dynamic_graphics_state.ds;

         bool is_anb = false;
         for (unsigned i = 0; i < batch->fb.bo_count; i++) {
            if (batch->fb.bos[i]->flags & PAN_KMOD_BO_FLAG_ANB) {
               is_anb = true;
               break;
            }
         }

         if (!is_anb && batch->frag_jc.first_job &&
             render->z_attachment.iview &&
             render->fb.layout.rt_count >= 1 &&
             render->color_attachments.fmts[0] != VK_FORMAT_UNDEFINED) {
            logged = true;
            panvk_diag_log("depth: test=%d write=%d cmp=%d bounds=%d clear=%f load=%d fmt=%d stencil=%d color=%d cfmt=%d extent=%ux%u",
                           ds->depth.test_enable, ds->depth.write_enable,
                           ds->depth.compare_op, ds->depth.bounds_test.enable,
                           render->fb.load.z.clear.depth,
                           render->fb.load.z.in_bounds_load,
                           render->z_attachment.fmt, ds->stencil.test_enable,
                           render->fb.layout.rt_count,
                           render->color_attachments.fmts[0],
                           render->fb.layout.width_px,
                           render->fb.layout.height_px);
         }
      }
   }

   {
      /* Diagnostic: content sample */
      const struct panvk_rendering_state *render =
         &cmdbuf->state.gfx.render;

      bool is_anb = false;
      for (unsigned i = 0; i < batch->fb.bo_count; i++) {
         if (batch->fb.bos[i]->flags & PAN_KMOD_BO_FLAG_ANB) {
            is_anb = true;
            break;
         }
      }

      static unsigned scene_batch_count = 0;
      static bool armed_logged = false;

      if (!is_anb && batch->frag_jc.first_job &&
          render->z_attachment.iview &&
          render->fb.layout.rt_count >= 1 &&
          render->color_attachments.fmts[0] != VK_FORMAT_UNDEFINED) {
         scene_batch_count++;

         if (!armed_logged) {
            armed_logged = true;
            panvk_diag_log("content: armed (sample at batch 10 and 100)");
         }

         if (scene_batch_count % 100 == 0)
            panvk_diag_log("content: batch %u (sample at 10 and 100)",
                           scene_batch_count);

         if (scene_batch_count == 10 || scene_batch_count == 100) {
            struct panvk_device *dev =
               to_panvk_device(cmdbuf->vk.base.device);
            VkDevice device = vk_device_to_handle(&dev->vk);

            if (cmdbuf->kbase_seq)
               pan_kmod_kbase_wait_seq(dev->kmod.dev, cmdbuf->kbase_seq);

            panvk_diag_log("content: fired batch=%u", scene_batch_count);

            for (unsigned i = 0; i < render->fb.layout.rt_count; i++) {
               struct panvk_image_view *iview =
                  render->color_attachments.iviews[i];
               if (!iview)
                  continue;
               VkImage image = panvk_image_to_handle(
                  container_of(iview->vk.image, struct panvk_image, vk));
               panvk_diag_sample_image(device, image,
                                       VK_IMAGE_ASPECT_COLOR_BIT,
                                       render->color_attachments.fmts[i],
                                       "color", scene_batch_count);
            }

            if (render->z_attachment.iview) {
               VkImage image = panvk_image_to_handle(container_of(
                  render->z_attachment.iview->vk.image, struct panvk_image,
                  vk));
               panvk_diag_sample_image(device, image,
                                       VK_IMAGE_ASPECT_DEPTH_BIT,
                                       render->z_attachment.fmt, "depth",
                                       scene_batch_count);
            }

            VkImage anb = panvk_diag_last_anb_image();
            if (anb != VK_NULL_HANDLE) {
               VK_FROM_HANDLE(panvk_image, anb_img, anb);
               panvk_diag_sample_image(device, anb,
                                       VK_IMAGE_ASPECT_COLOR_BIT,
                                       anb_img->vk.format, "anb",
                                       scene_batch_count);
            }
         }
      }
   }

   cmdbuf->cur_batch = NULL;
#if PAN_ARCH < 10
   /* Job indices belong to a batch's chain. */
   cmdbuf->state.gfx.xfb.last_job = 0;
#endif
}


VkResult
panvk_per_arch(cmd_alloc_fb_desc)(struct panvk_cmd_buffer *cmdbuf)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   if (batch->fb.desc.gpu)
      return VK_SUCCESS;

   struct panvk_rendering_state *render = &cmdbuf->state.gfx.render;
   const struct pan_fb_layout *fb = &render->fb.layout;
   bool has_zs_ext = pan_fb_has_zs(fb);
   batch->fb.layer_count = render->layer_count;
   unsigned fbd_size = pan_size(FRAMEBUFFER);

   if (has_zs_ext)
      fbd_size = ALIGN_POT(fbd_size, pan_alignment(ZS_CRC_EXTENSION)) +
                 pan_size(ZS_CRC_EXTENSION);

   fbd_size = ALIGN_POT(fbd_size, pan_alignment(RENDER_TARGET)) +
              (fb->rt_count * pan_size(RENDER_TARGET));

   batch->fb.bo_count = cmdbuf->state.gfx.render.fb.bo_count;
   memcpy(batch->fb.bos, cmdbuf->state.gfx.render.fb.bos,
          batch->fb.bo_count * sizeof(batch->fb.bos[0]));

   batch->fb.desc =
      panvk_cmd_alloc_dev_mem(cmdbuf, desc, fbd_size * batch->fb.layer_count,
                              pan_alignment(FRAMEBUFFER));
   batch->fb.desc_stride = fbd_size;

   return batch->fb.desc.gpu ? VK_SUCCESS : VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VkResult
panvk_per_arch(cmd_alloc_tls_desc)(struct panvk_cmd_buffer *cmdbuf, bool gfx)
{
   struct panvk_batch *batch = cmdbuf->cur_batch;

   assert(batch);
   if (!batch->tls.gpu) {
      batch->tls = panvk_cmd_alloc_desc(cmdbuf, LOCAL_STORAGE);
      if (!batch->tls.gpu)
         return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }

   return VK_SUCCESS;
}

VkResult
panvk_per_arch(cmd_prepare_tiler_context)(struct panvk_cmd_buffer *cmdbuf,
                                          uint32_t layer_idx)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_physical_device *phys_dev =
      to_panvk_physical_device(cmdbuf->vk.base.device->physical);
   struct panvk_batch *batch = cmdbuf->cur_batch;
   uint64_t tiler_desc;

   if (batch->tiler.ctx_descs.gpu) {
      tiler_desc =
         batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);
      goto out_set_layer_ctx;
   }

   const struct pan_fb_layout *fb = &cmdbuf->state.gfx.render.fb.layout;
   uint32_t layer_count = cmdbuf->state.gfx.render.layer_count;
   batch->tiler.heap_desc = panvk_cmd_alloc_desc(cmdbuf, TILER_HEAP);
   batch->tiler.ctx_descs =
      panvk_cmd_alloc_desc_array(cmdbuf, layer_count, TILER_CONTEXT);
   if (!batch->tiler.heap_desc.gpu || !batch->tiler.ctx_descs.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   tiler_desc =
      batch->tiler.ctx_descs.gpu + (pan_size(TILER_CONTEXT) * layer_idx);

   /* kbase: the batches take turns on the two heaps, in recording order within the command
    * buffer and, through the device, from one command buffer to the next. Recording order is
    * only a guess at queue order: where they disagree, two batches in a row share a heap and the
    * queue keeps them apart (panvk_vX_gpu_queue.c). */
   batch->tiler_heap = 0;
   if (dev->tiler_heap[1]) {
      batch->tiler_heap = cmdbuf->next_tiler_heap
                             ? cmdbuf->next_tiler_heap - 1
                             : p_atomic_read(&dev->tiler_heap_next) & 1;
      cmdbuf->next_tiler_heap = (batch->tiler_heap ^ 1) + 1;
      p_atomic_set(&dev->tiler_heap_next, batch->tiler_heap ^ 1);
   }
   const struct panvk_priv_bo *heap = dev->tiler_heap[batch->tiler_heap];

   pan_pack(&batch->tiler.heap_templ, TILER_HEAP, cfg) {
      cfg.size = pan_kmod_bo_size(heap->bo);
      cfg.base = heap->addr.dev;
      cfg.bottom = heap->addr.dev;
      cfg.top = cfg.base + cfg.size;
   }

   pan_pack(&batch->tiler.ctx_templ, TILER_CONTEXT, cfg) {
      cfg.hierarchy_mask = panvk_select_tiler_hierarchy_mask(
         phys_dev, &cmdbuf->state.gfx, pan_kmod_bo_size(heap->bo));
      cfg.fb_width = fb->width_px;
      cfg.fb_height = fb->height_px;
      cfg.heap = batch->tiler.heap_desc.gpu;
      cfg.sample_pattern = pan_sample_pattern(fb->sample_count);
#if PAN_ARCH == 9
      /* v9 takes the provoking vertex from the tiler context, as Panfrost does. */
      cfg.first_provoking_vertex =
         cmdbuf->state.gfx.render.first_provoking_vertex != U_TRISTATE_NO;
#endif
   }


   memcpy(batch->tiler.heap_desc.cpu, &batch->tiler.heap_templ,
          sizeof(batch->tiler.heap_templ));

   struct mali_tiler_context_packed *ctxs = batch->tiler.ctx_descs.cpu;

   assert(layer_count > 0);
   for (uint32_t i = 0; i < layer_count; i++) {
      STATIC_ASSERT(
         !(pan_size(TILER_CONTEXT) & (pan_alignment(TILER_CONTEXT) - 1)));

      memcpy(&ctxs[i], &batch->tiler.ctx_templ, sizeof(*ctxs));
   }

out_set_layer_ctx:
   if (PAN_ARCH >= 9)
      batch->tiler.ctx.valhall.desc = tiler_desc;
   else
      batch->tiler.ctx.bifrost.desc = tiler_desc;

   return VK_SUCCESS;
}

struct panvk_batch *
panvk_per_arch(cmd_open_batch)(struct panvk_cmd_buffer *cmdbuf)
{
   assert(!cmdbuf->cur_batch);
   cmdbuf->cur_batch =
      vk_zalloc(&cmdbuf->vk.pool->alloc, sizeof(*cmdbuf->cur_batch), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   assert(cmdbuf->cur_batch);
   cmdbuf->cur_batch->jobs = UTIL_DYNARRAY_INIT;
   cmdbuf->cur_batch->event_ops = UTIL_DYNARRAY_INIT;
   if (cmdbuf->pending_frag_wait) {
      cmdbuf->cur_batch->order |= PANVK_BATCH_WAIT_FRAG;
      cmdbuf->pending_frag_wait = false;
   }
   return cmdbuf->cur_batch;
}

VkResult
panvk_per_arch(cmd_init_poly_heap)(struct panvk_cmd_buffer *cmdbuf,
                                   unsigned *job_id)
{
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);
   struct panvk_batch *batch = cmdbuf->cur_batch;

   /* The first time poly_heap is used in a primary command buffer, we need to
    * reset the heap bottom position. */
   if (cmdbuf->state.uses_poly_heap ||
       cmdbuf->vk.level == VK_COMMAND_BUFFER_LEVEL_SECONDARY) {
      *job_id = 0;
      return VK_SUCCESS;
   }

   struct pan_ptr job =
      pan_pool_alloc_desc(&cmdbuf->desc_pool.base, WRITE_VALUE_JOB);
   if (!job.gpu)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;

   pan_section_pack(job.cpu, WRITE_VALUE_JOB, PAYLOAD, payload) {
      payload.type = MALI_WRITE_VALUE_TYPE_IMMEDIATE_32;
      payload.address = panvk_priv_mem_dev_addr(dev->poly_heap.state) +
         offsetof(struct poly_heap, bottom);
      payload.immediate_value = 0;
   }

   *job_id =
      pan_jc_add_job(&batch->vtc_jc, MALI_JOB_TYPE_WRITE_VALUE, false, false,
                     0, 0, &job, false);
   util_dynarray_append(&batch->jobs, job.cpu);

   cmdbuf->state.uses_poly_heap = true;

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(EndCommandBuffer)(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   panvk_per_arch(cmd_close_batch)(cmdbuf);

   panvk_pool_flush_maps(&cmdbuf->desc_pool);

   return vk_command_buffer_end(&cmdbuf->vk);
}

VKAPI_ATTR void VKAPI_CALL
panvk_per_arch(CmdPipelineBarrier2)(VkCommandBuffer commandBuffer,
                                    const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   /* Caches are flushed/invalidated at batch boundaries for now, nothing to do
    * for memory barriers assuming we implement barriers with the creation of a
    * new batch.
    * FIXME: We can probably do better with a CacheFlush job that has the
    * barrier flag set to true.
    */
   VkPipelineStageFlags2 dst = 0;
   for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++)
      dst |= pDependencyInfo->pMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++)
      dst |= pDependencyInfo->pBufferMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++)
      dst |= pDependencyInfo->pImageMemoryBarriers[i].dstStageMask;
   if (dst & ~PANVK_FRAG_ONLY_STAGES)
      cmdbuf->pending_frag_wait = true;

   if (cmdbuf->cur_batch) {
      panvk_per_arch(cmd_close_batch)(cmdbuf);
      panvk_per_arch(cmd_open_batch)(cmdbuf);
   }
}

static void
panvk_reset_cmdbuf(struct vk_command_buffer *vk_cmdbuf,
                   VkCommandBufferResetFlags flags)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);

   vk_command_buffer_reset(&cmdbuf->vk);

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      util_dynarray_fini(&batch->jobs);
      util_dynarray_fini(&batch->event_ops);

      vk_free(&cmdbuf->vk.pool->alloc, batch);
   }

   panvk_pool_reset(&cmdbuf->desc_pool);
   panvk_pool_reset(&cmdbuf->tls_pool);
   panvk_pool_reset(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_reset(cmdbuf, push_sets);

   memset(&cmdbuf->tls_stack, 0, sizeof(cmdbuf->tls_stack));
   cmdbuf->pending_frag_wait = false;
   cmdbuf->next_tiler_heap = 0;
   memset(&cmdbuf->state, 0, sizeof(cmdbuf->state));
}

static void
panvk_destroy_cmdbuf(struct vk_command_buffer *vk_cmdbuf)
{
   struct panvk_cmd_buffer *cmdbuf =
      container_of(vk_cmdbuf, struct panvk_cmd_buffer, vk);
   struct panvk_device *dev = to_panvk_device(cmdbuf->vk.base.device);

   list_for_each_entry_safe(struct panvk_batch, batch, &cmdbuf->batches, node) {
      list_del(&batch->node);
      util_dynarray_fini(&batch->jobs);
      util_dynarray_fini(&batch->event_ops);

      vk_free(&cmdbuf->vk.pool->alloc, batch);
   }

#if PAN_ARCH < 9
   panvk_shader_link_cleanup(&cmdbuf->state.gfx.link);
#endif

   panvk_pool_cleanup(&cmdbuf->desc_pool);
   panvk_pool_cleanup(&cmdbuf->tls_pool);
   panvk_pool_cleanup(&cmdbuf->varying_pool);
   panvk_cmd_buffer_obj_list_cleanup(cmdbuf, push_sets);
   vk_command_buffer_finish(&cmdbuf->vk);
   vk_free(&dev->vk.alloc, cmdbuf);
}

static VkResult
panvk_create_cmdbuf(struct vk_command_pool *vk_pool, VkCommandBufferLevel level,
                    struct vk_command_buffer **cmdbuf_out)
{
   struct panvk_device *device =
      container_of(vk_pool->base.device, struct panvk_device, vk);
   struct panvk_cmd_pool *pool =
      container_of(vk_pool, struct panvk_cmd_pool, vk);
   struct panvk_cmd_buffer *cmdbuf;

   cmdbuf = vk_zalloc(&device->vk.alloc, sizeof(*cmdbuf), 8,
                      VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (!cmdbuf)
      return panvk_error(device, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkResult result = vk_command_buffer_init_with_params(
      &cmdbuf->vk,
      &(struct vk_command_buffer_init_params) {
         .pool = &pool->vk,
         .ops = &panvk_per_arch(cmd_buffer_ops),
         .level = level,
         .needs_cmd_queue = level == VK_COMMAND_BUFFER_LEVEL_SECONDARY,
      });
   if (result != VK_SUCCESS) {
      vk_free(&device->vk.alloc, cmdbuf);
      return result;
   }

   panvk_cmd_buffer_obj_list_init(cmdbuf, push_sets);
   cmdbuf->vk.dynamic_graphics_state.vi = &cmdbuf->state.gfx.dynamic.vi;
   cmdbuf->vk.dynamic_graphics_state.ms.sample_locations =
      &cmdbuf->state.gfx.dynamic.sl;

   struct panvk_pool_properties desc_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_WB_MMAP),
      .slab_size = 64 * 1024,
      .label = "Command buffer descriptor pool",
      .prealloc = true,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->desc_pool, device, &pool->desc_bo_pool, NULL,
                   &desc_pool_props);

   struct panvk_pool_properties tls_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "TLS pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->tls_pool, device, &pool->tls_bo_pool, &pool->tls_big_bo_pool,
                   &tls_pool_props);

   struct panvk_pool_properties var_pool_props = {
      .create_flags =
         panvk_device_adjust_bo_flags(device, PAN_KMOD_BO_FLAG_NO_MMAP),
      .slab_size = 64 * 1024,
      .label = "Varying pool",
      .prealloc = false,
      .owns_bos = true,
      .needs_locking = false,
   };
   panvk_pool_init(&cmdbuf->varying_pool, device, &pool->varying_bo_pool,
                   &pool->varying_big_bo_pool,
                   &var_pool_props);

   list_inithead(&cmdbuf->batches);
   *cmdbuf_out = &cmdbuf->vk;
   return VK_SUCCESS;
}

const struct vk_command_buffer_ops panvk_per_arch(cmd_buffer_ops) = {
   .create = panvk_create_cmdbuf,
   .reset = panvk_reset_cmdbuf,
   .destroy = panvk_destroy_cmdbuf,
};

VKAPI_ATTR VkResult VKAPI_CALL
panvk_per_arch(BeginCommandBuffer)(VkCommandBuffer commandBuffer,
                                   const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(panvk_cmd_buffer, cmdbuf, commandBuffer);

   vk_command_buffer_begin(&cmdbuf->vk, pBeginInfo);
#if PAN_ARCH >= 9
   panvk_per_arch(cmd_inherit_desc_heaps)(cmdbuf, pBeginInfo);
#endif

   return VK_SUCCESS;
}
