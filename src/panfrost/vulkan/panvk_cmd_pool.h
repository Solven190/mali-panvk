/*
 * Copyright © 2021 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

#ifndef PANVK_CMD_POOL_H
#define PANVK_CMD_POOL_H

#include "vk_command_pool.h"

#include "panvk_mempool.h"

struct panvk_cmd_pool {
   struct vk_command_pool vk;
   struct panvk_bo_pool cs_bo_pool;
   struct panvk_bo_pool desc_bo_pool;
   struct panvk_bo_pool varying_bo_pool;
   /* Varying buffers over a slab (instanced draws), kept for reuse rather than made and freed
    * per draw. */
   struct panvk_bo_pool varying_big_bo_pool;
   struct panvk_bo_pool tls_bo_pool;
   struct panvk_bo_pool tls_big_bo_pool;
   struct list_head push_sets;
   simple_mtx_t push_sets_lock;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(panvk_cmd_pool, vk.base, VkCommandPool,
                               VK_OBJECT_TYPE_COMMAND_POOL)

struct panvk_cmd_pool_obj {
   struct list_head node;
   uint32_t magic;
};

#define PANVK_PUSH_SET_MAGIC 0x50555348

#endif
