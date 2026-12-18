#include "sift_common.hlsli"

// Low-shared-memory matcher for 32-lane subgroups. Each wave owns one 32x32
// query/train tile: lanes are train columns, and query descriptor words are
// broadcast across the wave. Sixteen waves process 512 query rows per group.
// This keeps several groups resident per SM instead of spending ~45 KiB of
// shared memory on a materialized dot matrix.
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
// SPIR-V BuiltIn SubgroupId and NumSubgroups. Vulkan does not specify a
// mapping between the local thread index and the subgroup that owns it.
[[vk::ext_builtin_input(40)]] static const uint subgroup_id;
[[vk::ext_builtin_input(38)]] static const uint subgroup_count;

groupshared uint train_tile[32][32];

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

// A workgroup with partially populated subgroups cannot shuffle all 32
// descriptor words. Let each thread reduce one row and one column directly.
int3 reduce_partial(uint query_base, uint train_base, uint local, bool column)
{
    int3 best = int3(0, -1, 0);
    for (uint i = 0u; i < 32u; ++i)
    {
        const uint row = query_base + (column ? i : local);
        const uint col = column ? local : i;
        uint dot = 0u;
        for (uint k = 0u; k < 32u; ++k)
            dot = dot4add_u8packed(query.Load((row * 32u + k) * 4u), train_tile[col][k], dot);
        insert(int(dot), int(column ? row : train_base + col), best);
    }
    return best;
}

[numthreads(512, 1, 1)]
void main(uint3 gtid : SV_GroupThreadID, uint3 gid : SV_GroupID)
{
    const uint tid = gtid.x;
    const uint train_base = gid.x * 32u;

    if (tid < 256u)
    {
        uint4 words = train.Load4(train_base * 128u + tid * 16u);
        [unroll] for (uint k = 0; k < 4; ++k)
            train_tile[tid / 8u][(tid % 8u) * 4u + k] = words[k];
    }
    GroupMemoryBarrierWithGroupSync();

    // At the fixed subgroup size of 32, exactly 16 subgroups are needed
    // to cover 512 invocations without any inactive lanes.
    if (subgroup_count != 16u)
    {
        const uint base = gid.y * 512u + (tid & ~31u);
        const uint local = tid & 31u;
        if (base + local < pc.query_count)
            store_partial(row_partials, gid.x * pc.query_count + base + local,
                          reduce_partial(base, train_base, local, false));
        if (pc.mutual != 0u && base < pc.query_count && train_base + local < pc.train_count)
            store_partial(col_partials, (base / 32u) * pc.train_count + train_base + local,
                          reduce_partial(base, train_base, local, true));
        return;
    }

    const uint lane = WaveGetLaneIndex();
    const uint query_base = gid.y * 512u + subgroup_id * 32u;
    // The final 512-row group can contain wholly absent 32-row waves.
    if (query_base >= pc.query_count) return;

    const bool valid_train = train_base + lane < pc.train_count;
    // One lane owns one train descriptor. Keep its 128 bytes in registers for
    // all 32 query rows handled by the wave instead of rereading shared memory
    // for every dot product.
    uint train_words[32];
    [unroll]
    for (uint word = 0u; word < 32u; ++word)
        train_words[word] = train_tile[lane][word];
    int3 column_best = int3(0, -1, 0);
    [unroll]
    for (uint row = 0u; row < 32u; ++row)
    {
        const uint query_index = query_base + row;
        const bool valid_query = query_index < pc.query_count;
        const uint query_word = query.Load((query_index * 32u + lane) * 4u);
        uint dot = 0u;
        [unroll]
        for (uint word = 0u; word < 32u; ++word)
            dot = dot4add_u8packed(WaveReadLaneAt(query_word, word),
                                   train_words[word], dot);

        if (valid_query && valid_train)
            insert(int(dot), int(query_index), column_best);

        const uint candidate = valid_train ? dot : 0u;
        // The score needs only 19 bits. Pack the reverse lane in its low five
        // bits so one max reduction returns both the highest score and, for
        // ties, the lowest train index.
        const uint packed_candidate = valid_train && candidate != 0u
            ? (candidate << 5u) | (31u - lane)
            : 0u;
        const uint packed_best = WaveActiveMax(packed_candidate);
        const uint best_value = packed_best >> 5u;
        const uint best_lane = packed_best == 0u
            ? 0xffffffffu
            : 31u - (packed_best & 31u);
        const uint second_value = WaveActiveMax(
            valid_train && lane != best_lane ? candidate : 0u);
        if (lane == 0u && valid_query)
        {
            const int best_index = best_lane == 0xffffffffu
                ? -1
                : int(train_base + best_lane);
            store_partial(row_partials,
                          gid.x * pc.query_count + query_index,
                          int3(int(best_value), best_index, int(second_value)));
        }
    }

    if (pc.mutual != 0u && valid_train)
        store_partial(col_partials,
                      (query_base / 32u) * pc.train_count + train_base + lane,
                      column_best);
}
