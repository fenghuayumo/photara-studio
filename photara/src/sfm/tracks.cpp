#include "sfm/tracks.hpp"

#include "core/logging.hpp"
#include "parallel/thread_pool.hpp"
#include "sfm/triangulation.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <cstdint>
#include <vector>

namespace photara::sfm {
namespace {

// Each root owns a circular list of the features in its track. Splicing
// two lists is constant time, without a heap allocation per feature/union.
// Preserve the old union-by-rank tie break: root order determines track IDs.
struct DisjointSet {
    struct Node {
        Index parent;
        Index next;
        Index image;
    };
    std::vector<Node> nodes;
    std::vector<std::uint8_t> rank;
    std::vector<std::uint64_t> seen;
    std::uint64_t generation{};

    DisjointSet(std::size_t features, std::size_t images)
        : rank(features, 0), seen(images, 0) {
        nodes.reserve(features);
        for (std::size_t i = 0; i < features; ++i) {
            const auto id = static_cast<Index>(i);
            nodes.push_back({id, id, k_invalid});
        }
    }

    Index find(Index x) {
        while (nodes[x].parent != x) {
            nodes[x].parent = nodes[nodes[x].parent].parent;
            x = nodes[x].parent;
        }
        return x;
    }

    // An untouched singleton can participate in a weak cycle. Use its
    // endpoint image without modifying the frozen strong components.
    bool overlaps(Index a, Index b, Index image_a, Index image_b) {
        if (nodes[a].next == a || nodes[b].next == b) {
            if (nodes[b].next == b) {
                std::swap(a, b);
                std::swap(image_a, image_b);
            }
            if (nodes[b].next == b) return image_a == image_b;
            Index i = b;
            do {
                if (nodes[i].image == image_a) return true;
                i = nodes[i].next;
            } while (i != b);
            return false;
        }
        ++generation;
        Index i = a;
        do {
            seen[nodes[i].image] = generation;
            i = nodes[i].next;
        } while (i != a);
        i = b;
        do {
            if (seen[nodes[i].image] == generation) return true;
            i = nodes[i].next;
        } while (i != b);
        return false;
    }

    bool merge(Index first, Index second, Index image1, Index image2) {
        nodes[first].image = image1;
        nodes[second].image = image2;
        Index a = find(first), b = find(second);
        if (a == b || overlaps(a, b, image1, image2)) return false;
        if (rank[a] < rank[b]) std::swap(a, b);
        nodes[b].parent = a;
        if (rank[a] == rank[b]) ++rank[a];
        std::swap(nodes[a].next, nodes[b].next);
        return true;
    }
};

}  // namespace

void rebuild_track_index(Scene& scene) {
    scene.image_tracks.assign(scene.images.size(), {});
    std::vector<std::size_t> counts(scene.images.size(), 0);
    for (const Track& track : scene.tracks)
        for (const Observation& observation : track.observations)
            if (observation.image_id < counts.size())
                ++counts[observation.image_id];
    for (std::size_t image_id = 0; image_id < counts.size(); ++image_id)
        scene.image_tracks[image_id].reserve(counts[image_id]);
    for (Index track_id = 0; track_id < scene.tracks.size(); ++track_id) {
        for (const Observation& observation :
             scene.tracks[track_id].observations) {
            if (observation.image_id >= scene.image_tracks.size()) continue;
            scene.image_tracks[observation.image_id].push_back(
                {track_id, observation.feature_id});
        }
    }
}

void build_tracks(Scene& scene, const float min_pair_weight,
                  const bool retain_cycle_supported_links) {
    core::StageScope stage("sfm.build_tracks", core::LogLevel::info, "cpu");
    scene.tracks.clear();
    scene.image_tracks.clear();
    std::size_t total_features = 0;
    for (const auto& image : scene.images)
        total_features += image.features.keypoints.size();
    if (total_features == 0) return;

    std::vector<Index> feature_offsets(scene.images.size() + 1, 0);
    for (std::size_t image_id = 0; image_id < scene.images.size(); ++image_id) {
        feature_offsets[image_id + 1] =
            feature_offsets[image_id] +
            static_cast<Index>(
                scene.images[image_id].features.keypoints.size());
    }

    DisjointSet ds(total_features, scene.images.size());

    core::ProgressReporter progress("build tracks", scene.pairs.size());
    std::vector<Index> pair_order(scene.pairs.size());
    std::iota(pair_order.begin(), pair_order.end(), Index{0});
    std::stable_sort(
        pair_order.begin(), pair_order.end(),
        [&](const Index left, const Index right) {
            const float weight_left = scene.pairs[left].composite_weight();
            const float weight_right = scene.pairs[right].composite_weight();
            if (weight_left != weight_right) return weight_left > weight_right;
            return left < right;
        });
    for (const Index pair_index : pair_order) {
        progress.advance();
        const ImagePair& pair = scene.pairs[pair_index];
        if (!pair.active || pair.matches.empty()) continue;
        if (pair.composite_weight() <= min_pair_weight) continue;
        for (const FeatureMatch& match : pair.matches)
            ds.merge(feature_offsets[pair.id1] + match.query,
                     feature_offsets[pair.id2] + match.train, pair.id1, pair.id2);
    }
    if (retain_cycle_supported_links && min_pair_weight > 0) {
        struct Link { Index first, second, root1, root2, order; };
        std::vector<Link> links;
        // Freeze support before any weak union: new weak links cannot certify
        // one another recursively. Two distinct image pairs must connect the
        // same disjoint strong components, closing a multi-view feature cycle.
        for (Index order = 0; order < pair_order.size(); ++order) {
            const auto& pair = scene.pairs[pair_order[order]];
            const float weight = pair.composite_weight();
            if (!pair.active || !pair.relative_pose || pair.zero_baseline ||
                !std::isfinite(weight) || weight <= 0 || weight > min_pair_weight) continue;
            for (const auto& match : pair.matches) {
                const Index first = feature_offsets[pair.id1] + match.query;
                const Index second = feature_offsets[pair.id2] + match.train;
                Index r1 = ds.find(first), r2 = ds.find(second);
                if (r1 == r2) continue;
                if (ds.nodes[r1].image == k_invalid && ds.nodes[r2].image == k_invalid) continue;
                if (ds.overlaps(r1, r2, pair.id1, pair.id2)) continue;
                if (r2 < r1) std::swap(r1, r2);
                links.push_back({first, second, r1, r2, order});
            }
        }
        std::sort(links.begin(), links.end(), [](const auto& a, const auto& b) {
            if (a.root1 != b.root1) return a.root1 < b.root1;
            if (a.root2 != b.root2) return a.root2 < b.root2;
            return a.order < b.order;
        });
        std::size_t kept = 0;
        for (std::size_t begin = 0; begin < links.size();) {
            std::size_t end = begin + 1;
            while (end < links.size() && links[end].root1 == links[begin].root1 &&
                   links[end].root2 == links[begin].root2) ++end;
            if (links[begin].order != links[end - 1].order)
                for (std::size_t i = begin; i < end; ++i) links[kept++] = links[i];
            begin = end;
        }
        links.resize(kept);
        // Preserve the same confidence ordering as the strong pass. Components
        // may now overlap after other accepted groups; merge rechecks conflicts.
        std::sort(links.begin(), links.end(), [](const auto& a, const auto& b) {
            if (a.order != b.order) return a.order < b.order;
            if (a.first != b.first) return a.first < b.first;
            return a.second < b.second;
        });
        std::size_t merged = 0;
        for (const auto& link : links) {
            const auto& pair = scene.pairs[pair_order[link.order]];
            merged += ds.merge(link.first, link.second, pair.id1, pair.id2);
        }
        core::Logger::instance().debug("track weak-link cycles: certified_matches=", kept,
            " merged_components=", merged);
    }
    // Emit in ascending root order, sorting only the observations of each
    // track instead of sorting a second copy of every matched observation.
    std::size_t track_count = 0;
    for (std::size_t i = 0; i < ds.nodes.size(); ++i)
        track_count += ds.nodes[i].parent == i && ds.nodes[i].next != i;
    scene.tracks.reserve(track_count);
    for (std::size_t root = 0; root < ds.nodes.size(); ++root) {
        if (ds.nodes[root].parent != root || ds.nodes[root].next == root) continue;
        auto& observations = scene.tracks.emplace_back().observations;
        std::size_t length = 1;
        for (Index j = ds.nodes[root].next; j != root; j = ds.nodes[j].next) ++length;
        observations.reserve(length);
        Index i = static_cast<Index>(root);
        do {
            const auto& node = ds.nodes[i];
            observations.push_back({node.image, i - feature_offsets[node.image]});
            i = node.next;
        } while (i != root);
        std::sort(observations.begin(), observations.end(),
                  [](const Observation& a, const Observation& b) {
                      return a.image_id < b.image_id;
                  });
    }
    rebuild_track_index(scene);
}

namespace {

struct TrackFilterStats {
    double sum_px{0.0};
    double sum_cos_angle{0.0};
    double average_distance{0.0};
    unsigned observations{0};
    bool triangulated{false};
};

TrackFilterStats filter_track(
    Scene& scene, Track& track, const float max_reproj_error_px,
    const float min_angle_deg) {
    TrackFilterStats stats;
    // Reclassification can expose a different registered-outlier suffix.
    track.split_generation = 0;
    track.num_inliers = 0;
    if (!track.is_valid()) return stats;
    double track_distance = 0.0;
    unsigned kept = 0;
    for (unsigned i = 0; i < track.observations.size(); ++i) {
        const Observation& obs = track.observations[i];
        if (obs.image_id >= scene.images.size()) continue;
        const Image& image = scene.images[obs.image_id];
        if (!image.registered ||
            obs.feature_id >= image.features.keypoints.size())
            continue;
        const PinholeCamera& camera = scene.camera_of(image);
        const Vec3 Xc = image.pose.transform_world_to_camera(track.position);
        const auto& kp = image.features.keypoints[obs.feature_id];
        const Vec3 observed = camera.unproject_normalized({kp.x, kp.y});
        const double norm = Xc.norm();
        if (!(norm > 1e-12)) continue;
        const double cosine = observed.dot(Xc) / norm;
        const double minimum_cosine =
            std::cos(camera.pixel_error_to_angular(max_reproj_error_px));
        if (cosine < minimum_cosine) continue;
        // Equirectangular pixels are compared in the tangent plane: a pixel
        // distance would wrap at the azimuth seam and collapse at the poles.
        double error = 0.0;
        if (camera.is_equirectangular()) {
            const auto local =
                camera.local_reprojection(Xc, Vec2(kp.x, kp.y));
            if (!local.valid) continue;
            error = local.residual.norm();
        } else {
            const Vec2 projected = camera.project(Xc);
            error = (projected - Vec2(kp.x, kp.y)).norm();
        }
        if (!std::isfinite(error) || error > max_reproj_error_px) continue;
        if (kept != i)
            std::swap(track.observations[kept], track.observations[i]);
        ++kept;
        stats.sum_px += error;
        stats.sum_cos_angle += cosine;
        track_distance += norm;
    }
    track.num_inliers =
        static_cast<std::uint8_t>(std::min<unsigned>(kept, 255));
    if (track.num_inliers < 2 ||
        track_min_ray_angle_deg(track, scene) < min_angle_deg) {
        track.num_inliers = 0;
        return {};
    }
    stats.observations = track.num_inliers;
    stats.average_distance =
        track_distance / static_cast<double>(track.num_inliers);
    stats.triangulated = true;
    return stats;
}

std::pair<float, float> summarize_filter_stats(
    const std::vector<TrackFilterStats>& stats) {
    double sum_px = 0.0;
    double sum_cos_angle = 0.0;
    unsigned counted = 0;
    for (const TrackFilterStats& value : stats) {
        if (!value.triangulated) continue;
        sum_px += value.sum_px;
        sum_cos_angle += value.sum_cos_angle;
        counted += value.observations;
    }
    if (counted == 0) return {0.F, 0.F};
    return {
        static_cast<float>(sum_px / counted),
        static_cast<float>(
            std::acos(std::clamp(
                sum_cos_angle / counted, -1.0, 1.0)) *
            180.0 / 3.14159265358979323846)};
}

}  // namespace

std::pair<float, float> filter_tracks(
    Scene& scene,
    const float max_reproj_error_px,
    const float min_angle_deg,
    const float mult_depth_near,
    const float mult_depth_far) {
    core::StageScope stage("sfm.filter_tracks", core::LogLevel::debug, "cpu");
    std::vector<TrackFilterStats> stats(scene.tracks.size());
    const unsigned threads = parallel::resolve_thread_count(scene.thread_count);
    parallel::parallel_for(scene.tracks.size(), threads, [&](const std::size_t i) {
        stats[i] = filter_track(
            scene, scene.tracks[i], max_reproj_error_px, min_angle_deg);
    });

    std::vector<double> average_distances;
    average_distances.reserve(scene.tracks.size());
    for (const TrackFilterStats& value : stats)
        if (value.triangulated)
            average_distances.push_back(value.average_distance);

    if (average_distances.size() > 1000 &&
        (mult_depth_near > 0.F || mult_depth_far > 0.F)) {
        std::vector<double> sorted = average_distances;
        std::nth_element(
            sorted.begin(), sorted.begin() + sorted.size() / 2, sorted.end());
        const double median = sorted[sorted.size() / 2];
        const double minimum =
            mult_depth_near > 0.F ? mult_depth_near * median : 0.0;
        const double maximum =
            mult_depth_far > 0.F
            ? mult_depth_far * median
            : std::numeric_limits<double>::max();
        parallel::parallel_for(
            scene.tracks.size(), threads, [&](const std::size_t i) {
                if (!stats[i].triangulated) return;
                if (stats[i].average_distance < minimum ||
                    stats[i].average_distance > maximum)
                    scene.tracks[i].num_inliers = 0;
            });
    }
    unsigned kept_tracks = 0;
    for (const Track& track : scene.tracks)
        kept_tracks += track.is_triangulated() ? 1U : 0U;
    const std::pair<float, float> result = summarize_filter_stats(stats);
    unsigned counted = 0;
    for (const TrackFilterStats& value : stats)
        counted += value.triangulated ? value.observations : 0U;
    core::Logger::instance().debug(
        "track filter: kept=", kept_tracks, '/', scene.tracks.size(),
        " observations=", counted, " mean_reproj_px=", result.first,
        " mean_angle_deg=", result.second);
    return result;
}

std::pair<float, float> filter_tracks(
    Scene& scene,
    const std::vector<Index>& track_ids,
    const float max_reproj_error_px,
    const float min_angle_deg) {
    core::StageScope stage(
        "sfm.filter_dirty_tracks", core::LogLevel::debug);
    std::vector<Index> candidates = track_ids;
    candidates.erase(
        std::remove_if(
            candidates.begin(), candidates.end(),
            [&](const Index track_id) {
                return track_id >= scene.tracks.size();
            }),
        candidates.end());
    std::sort(candidates.begin(), candidates.end());
    candidates.erase(
        std::unique(candidates.begin(), candidates.end()), candidates.end());

    std::vector<TrackFilterStats> stats(candidates.size());
    const unsigned threads = parallel::resolve_thread_count(scene.thread_count);
    parallel::parallel_for(candidates.size(), threads, [&](const std::size_t i) {
        stats[i] = filter_track(
            scene, scene.tracks[candidates[i]], max_reproj_error_px,
            min_angle_deg);
    });
    unsigned kept = 0;
    unsigned observations = 0;
    for (const TrackFilterStats& value : stats) {
        kept += value.triangulated ? 1U : 0U;
        observations += value.triangulated ? value.observations : 0U;
    }
    const auto result = summarize_filter_stats(stats);
    core::Logger::instance().debug(
        "dirty track filter: kept=", kept, '/', candidates.size(),
        " observations=", observations,
        " mean_reproj_px=", result.first,
        " mean_angle_deg=", result.second);
    return result;
}

}  // namespace photara::sfm
