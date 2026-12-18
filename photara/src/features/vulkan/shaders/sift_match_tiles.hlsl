#include "sift_common.hlsli"

// Translation of the CUDA `tiles` kernel: one workgroup per descriptor tile
// keeps the tile in groupshared memory, computes the integer dot-product
// matrix, and reduces per-row and (optionally) per-column top-two matches.
// Partials use the CUDA layout rows[x_tile * nq + query] and
// cols[y_tile * nt + train], stored as three int32 words (dot, index, second).
struct PushConstants
{
    uint query_count;
    uint train_count;
    uint mutual;
    uint pad0;
};

[[vk::binding(0, 0)]] RWByteAddressBuffer query;
[[vk::binding(1, 0)]] RWByteAddressBuffer train;
[[vk::binding(2, 0)]] RWByteAddressBuffer row_partials;
[[vk::binding(3, 0)]] RWByteAddressBuffer col_partials;
[[vk::push_constant]] ConstantBuffer<PushConstants> pc;

// Query rows per tile. Taller tiles amortize the per-tile work, but cost
// shared memory, so the host picks the tallest tile the device can host
// (see Context::descriptor_tile_plan). Measured on a 12000x12000 descriptor
// pair: 64 rows halve the 32-row cost (22.0 -> 11.3 ms) and 128 rows halve
// it again (-> 6.5 ms). The 160-row variant is the largest multiple of 32
// that fits a 48 KiB shared-memory limit and cuts another ~7% on the 72-image
// 1080x1920 capture benchmark.
#ifndef TILE_ROWS
#define TILE_ROWS 32
#endif

groupshared uint4 query_tile[TILE_ROWS][8]; // TILE_ROWS x 128 bytes
groupshared uint4 train_tile[32][8];
groupshared int dots[TILE_ROWS][32];

uint byte_dot(uint a, uint b)
{
#if defined(PHOTARA_MATCH_DP4A)
    // One instruction per four bytes; the integer result is identical to the
    // scalar expansion below.
    return dot4add_u8packed(a, b, 0u);
#else
    return ((a & 0xffu) * (b & 0xffu)) +
           (((a >> 8) & 0xffu) * ((b >> 8) & 0xffu)) +
           (((a >> 16) & 0xffu) * ((b >> 16) & 0xffu)) +
           (((a >> 24) & 0xffu) * ((b >> 24) & 0xffu));
#endif
}

void insert(int value, int index, inout int3 best)
{
    if (value > best.x)
    {
        best.z = best.x;
        best.x = value;
        best.y = index;
    }
    else
    {
        best.z = max(best.z, value);
    }
}

void store_partial(RWByteAddressBuffer buffer, uint index, int3 value)
{
    buffer.Store3(index * 12u, uint3(asuint(value.x), asuint(value.y), asuint(value.z)));
}

[numthreads(256, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid = gtid.x;
    const uint query_base = gid.y * TILE_ROWS;
    const uint train_base = gid.x * 32u;

    // The device cache zero-pads descriptors to complete 32-row tiles.
    // A tall query tile can extend beyond that final padded block.
    const uint padded_query_count = (pc.query_count + 31u) & ~31u;
    for (uint e = tid; e < TILE_ROWS * 8u; e += 256u)
    {
        const uint row = query_base + e / 8u;
        query_tile[e / 8u][e % 8u] = row < padded_query_count
            ? query.Load4(row * 128u + (e % 8u) * 16u) : 0u;
    }
    train_tile[tid / 8u][tid % 8u] = train.Load4(train_base * 128u + tid * 16u);
    GroupMemoryBarrierWithGroupSync();

    for (uint e = tid; e < TILE_ROWS * 32u; e += 256u)
    {
        const uint r = e >> 5u;
        const uint c = e & 31u;
        uint dot = 0u;
#if defined(PHOTARA_MATCH_DP4A)
        [unroll]
        for (uint k = 0u; k < 32u; ++k)
        {
            dot = dot4add_u8packed(query_tile[r][k / 4u][k % 4u], train_tile[c][k / 4u][k % 4u], dot);
        }
#else
        [unroll]
        for (uint k = 0u; k < 32u; ++k)
        {
            dot += byte_dot(query_tile[r][k / 4u][k % 4u], train_tile[c][k / 4u][k % 4u]);
        }
#endif
        dots[r][c] = int(dot);
    }
    GroupMemoryBarrierWithGroupSync();

    // Row partials keep one entry per (32-column train block, query row): the
    // tile height only changes how many rows one workgroup covers.
    if (tid < TILE_ROWS && query_base + tid < pc.query_count)
    {
        int3 best = int3(0, -1, 0);
        [unroll] for (uint c = 0u; c < 32u; ++c)
        {
            insert(dots[tid][c], int(train_base + c), best);
        }
        store_partial(row_partials,
                      (train_base / 32u) * pc.query_count + query_base + tid, best);
    }

    // Column partials stay per 32 query rows, so each half of a tall tile
    // reduces its own rows.
    // Other lanes reduce columns concurrently. A padded row/column scores
    // zero and cannot displace a valid match or change the first-index tie.
    if (pc.mutual != 0u && tid >= TILE_ROWS)
    {
        for (uint column = tid - TILE_ROWS; column < TILE_ROWS; column += 256u - TILE_ROWS)
        {
            const uint block = column / 32u;
            const uint c = column % 32u;
            const uint row0 = query_base + block * 32u;
            if (row0 >= pc.query_count || train_base + c >= pc.train_count) continue;
            int3 best = int3(0, -1, 0);
            [unroll] for (uint r = 0u; r < 32u; ++r)
                insert(dots[block * 32u + r][c], int(row0 + r), best);
            store_partial(col_partials, (row0 / 32u) * pc.train_count + train_base + c, best);
        }
    }
}
