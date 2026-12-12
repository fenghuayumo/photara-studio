#include "app.hpp"
#include "control/control_bus.hpp"
#include "control/control_state.hpp"
#include "splat/formats.hpp"
#include "project/document.hpp"

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <fstream>
#include <stdexcept>
#include <thread>

using namespace editor::control;

namespace {
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

photara::splat::GaussianModel fixture() {
    using photara_tensor::Tensor;
    constexpr auto cpu = photara_tensor::Device::CPU;
    photara::splat::GaussianModel result;
    result.sh_degree = 0;
    result.means = Tensor::from_vector({1.F, 0.F, 0.F}, {1U, 3U}, cpu);
    result.log_scales = Tensor::from_vector({-1.F, -1.F, -1.F}, {1U, 3U}, cpu);
    result.quaternions = Tensor::from_vector({1.F, 0.F, 0.F, 0.F}, {1U, 4U}, cpu);
    result.opacity_logits = Tensor::from_vector({1.F}, {1U, 1U}, cpu);
    result.sh = Tensor::from_vector({0.F, 0.F, 0.F}, {1U, 1U, 3U}, cpu);
    return result;
}
}

int main() {
    const auto folder = std::filesystem::temp_directory_path() /
        ("photara_control_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::filesystem::create_directories(folder);
#if defined(_WIN32)
    _putenv_s("APPDATA", folder.string().c_str());
#else
    setenv("XDG_CONFIG_HOME", folder.string().c_str(), 1);
#endif
    try {
        editor::App app;
        app.compute_gpu_uuid = "0123456789abcdef0123456789abcdef";
        editor::store_editor_preferences(app);
        editor::App restored_preferences;
        editor::load_editor_preferences(restored_preferences);
        require(restored_preferences.compute_gpu_uuid == app.compute_gpu_uuid,
                "GPU UUID preference did not round-trip");
        app.compute_gpu_uuid.clear();
        editor::store_editor_preferences(app);
        editor::load_editor_preferences(restored_preferences);
        require(restored_preferences.compute_gpu_uuid.empty(), "Automatic GPU preference was not restored");
        ControlBus bus;
        bus.set_session_id("contract-test");
        const auto call = [&](const std::string& method, const json& params = json::object(),
                              const std::string& request = "") {
            auto future = bus.submit(method, params, "test", request);
            bus.pump_main_thread(app);
            bus.pump_post_present(app);
            return future.get();
        };
        const int iterations = app.settings.iterations;
        require(ok(call("studio.params.patch", {{"patch", {{"filter_mode", "mip3d"}}}})) &&
            app.settings.filter_mode == 2, "filter mode patch failed");
        require(!ok(call("studio.params.patch", {{"patch", {{"filter_mode", "mip"}}}})),
            "unsupported combined filter mode accepted");
        for (const auto& name : json::array({"photara", "densify_photara", "adc_igs", 0}))
            require(ok(call("studio.params.patch", {{"patch", {{"strategy", name}}}})),
                    "Photara strategy spelling not accepted");
        for (const auto& other : json::array({"adc_plus", "dense_adaptive", "emc", 1, 2}))
            require(!ok(call("studio.params.patch", {{"patch", {{"strategy", other}}}})),
                    "Studio accepted an alternative densification strategy");
        require(!ok(call("studio.params.patch", {{"patch", {{"iterations", 17}, {"strategy", "invalid"}}}})), "invalid patch accepted");
        require(app.settings.iterations == iterations, "failed patch partially modified settings");
        require(ok(call("studio.params.patch", {{"patch", {{"iterations", 17}}}}, "patch-1")), "valid patch failed");
        require(ok(call("studio.params.patch", {{"patch", {{"iterations", 18}}}})), "second patch failed");
        require(ok(call("studio.params.patch", {{"patch", {{"iterations", 17}}}}, "patch-1")), "retry failed");
        require(app.settings.iterations == 18, "retry executed twice");
        require(error_code(call("studio.params.patch", {{"patch", {{"iterations", 19}}}}, "patch-1")) == "CONFLICT", "request ID conflict not detected");

        // Duplicate submissions before execution must share the same outcome.
        auto a = bus.submit("studio.params.patch", {{"patch", {{"iterations", 20}}}}, "test", "pending");
        auto b = bus.submit("studio.params.patch", {{"patch", {{"iterations", 20}}}}, "test", "pending");
        bus.pump_main_thread(app);
        require(a.get() == b.get(), "in-flight retry differs");
        require(error_code(call("studio.job.control", {{"action", 7}})) == "INVALID_REQUEST", "malformed deferred command escaped validation");

        auto expired = bus.submit("studio.params.patch", {{"patch", {{"iterations", 21}}}}, "test", "expired");
        std::this_thread::sleep_for(std::chrono::milliseconds(5100));
        bus.pump_main_thread(app);
        require(error_code(expired.get()) == "EXPIRED" && app.settings.iterations == 20, "expired command changed settings");

        const auto id = bus.begin_operation("train", "test");
        bus.mark_operation_cancelled();
        require(call("studio.job.status", {{"op_id", id}})["job"]["status"] == "cancelled", "cancelled result lost");
        const auto newer = bus.begin_operation("align", "test");
        require(call("studio.job.status", {{"op_id", id}})["job"]["op_id"] == id, "status followed a newer operation");
        require(error_code(call("studio.job.status", {{"op_id", "missing"}})) == "NOT_FOUND", "unknown operation accepted");
        require(call("studio.job.status", {{"op_id", newer}})["job"]["status"] == "failed", "failed operation reported success");

        require(error_code(call("studio.job.start", {{"stage", "export_sfm"}, {"dry_run", true}})) == "PRECONDITION_FAILED", "SfM dry-run action missing");
        const float yaw = app.camera.yaw;
        require(!ok(call("studio.view.patch", {{"patch", {{"yaw", 1.0}, {"distance", -1}}}})), "invalid camera patch accepted");
        require(app.camera.yaw == yaw, "failed camera patch partially applied");
        const auto view = call("studio.view.patch", {{"patch", {{"target", {1, 2, 3}}, {"yaw", 1.0}, {"projection", "orthographic"}, {"ortho_height", 7}}}});
        require(ok(view) && app.camera.target.z == 3 && app.camera.ortho_height == 7, "camera patch failed");

        auto quality = call("studio.inspect.quality");
        require(quality["checks"][0]["status"] == "unknown", "missing alignment passed quality gate");
        app.scene.total_views = 10; app.scene.registered_views = 9; app.scene.mean_reprojection = 1.F;
        require(call("studio.inspect.quality")["checks"][0]["status"] == "passed", "good alignment failed quality gate");
        app.scene.registered_views = 2;
        require(call("studio.inspect.quality")["checks"][0]["status"] == "failed", "bad alignment passed quality gate");
        require(!ok(call("studio.inspect.quality", {{"min_registered_ratio", 2}})), "invalid threshold accepted");
        require(!ok(call("studio.edit.apply", {{"action", "undo"}})), "unloaded edit accepted");
        {
            editor::SplatEdit selection;
            const float means[]{0, 0, 0, 1, 0, 0};
            const float scales[]{-1, -1, -1, -1, -1, -1};
            const float quats[]{1, 0, 0, 0, 1, 0, 0, 0};
            const float opacity[]{1, 1};
            editor::SplatEdit::Host host;
            host.means = means;
            host.log_scales = scales;
            host.quaternions = quats;
            host.opacity_logits = opacity;
            host.count = 2;
            selection.sync("selection-test", host);
            selection.select_all();
            require(selection.selected_count() == 2 && selection.can_undo(), "select all failed");
            selection.undo_edit(app);
            require(selection.selected_count() == 0 && selection.can_redo(), "selection undo failed");
            selection.redo_edit(app);
            require(selection.selected_count() == 2, "selection redo failed");
        }
        const auto mesh_source = folder / "triangle.ply";
        {
            std::ofstream out(mesh_source);
            out << "ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\n"
                   "element face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1 0 0\n0 1 0\n3 0 1 2\n";
        }
        app.imported_mesh_source = mesh_source;
        app.has_mesh = true;
        for (const auto& format : {"ply", "obj", "glb"}) {
            const auto destination = folder / (std::string("export.") + format);
            require(ok(call("studio.export.mesh", {{"path", editor::path_to_utf8(destination)}, {"format", format}})), "mesh export failed");
            require(std::filesystem::file_size(destination) > 0, "mesh export is empty");
        }
        app.imported_mesh_source.clear();
        app.has_mesh = false;

        // Run save/export against a small in-memory cloud without a GPU or model download.
        app.composed_model = std::make_shared<photara::splat::GaussianModel>(fixture());
        editor::GaussianModelEntry entry;
        entry.name = "fixture";
        entry.cached_model = app.composed_model;
        app.gaussian_models.push_back(std::move(entry));
        app.has_model = true;
        const auto exported = folder / "model.ply";
        require(ok(call("studio.export.model", {{"path", editor::path_to_utf8(exported)}, {"sh_degree", 0}})), "model export failed");
        require(app.splat_export.job.valid(), "PLY export did not start in background");
        app.splat_export.job.wait();
        editor::poll_splat_export(app);
        require(app.splat_export.error.empty(), "Background PLY export failed");
        require(photara::splat::load_gaussians(exported, photara_tensor::Device::CPU).size() == 1, "exported model invalid");
        require(error_code(call("studio.export.model", {{"path", editor::path_to_utf8(exported)}})) == "ALREADY_EXISTS", "export overwrote without request");
        require(ok(call("studio.export.model", {{"path", editor::path_to_utf8(exported)}, {"overwrite", true}})), "explicit overwrite failed");
        app.splat_export.job.wait();
        editor::poll_splat_export(app);
        require(app.splat_export.error.empty(), "Background overwrite failed");
        const auto xt = folder / "model.sog-xt";
        const auto result = call("studio.export.model", {{"path", editor::path_to_utf8(xt)}, {"format", "sog-xt"}, {"sh_degree", 0}});
        require(ok(result) && app.splat_export.job.valid(), "SOG-XT export did not start in background");
        require(snapshot_job(app, bus).at("splat_export").at("running").get<bool>(), "SOG-XT export status unavailable");
        app.splat_export.job.wait();
        editor::poll_splat_export(app);
        require(app.splat_export.error.empty() && !app.splat_export.job.valid() &&
                photara::splat::load_gaussians(xt, photara_tensor::Device::CPU).size() == 1,
                "Background SOG-XT export failed");
        require(ok(call("studio.params.patch", {{"patch", {{"splat_format", "sog-xt"}}}})) &&
                app.settings.splat_format == 6, "SOG-XT settings patch failed");
        const auto project = folder / "session.ascan";
        require(ok(call("studio.project.save", {{"path", editor::path_to_utf8(project)}})), "project save failed");
        const auto archive = photara::project::Archive::open(project);
        require(!archive.chunk(photara::project::ChunkType::gaussians).empty(), "saved project lacks gaussians");
        require(ok(call("studio.project.save")), "save to current project failed");
        require(!ok(call("studio.project.save", {{"path", "relative.ascan"}})), "relative output accepted");

        // set_dataset must defer to post-present alongside open and set_source.
        auto deferred_dataset = bus.submit(
            "studio.project.set_dataset", {{"path", editor::path_to_utf8(folder / "missing_dataset")}}, "test");
        bus.pump_main_thread(app);
        require(deferred_dataset.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready,
                "set_dataset executed before post-present");
        bus.pump_post_present(app);
        require(error_code(deferred_dataset.get()) == "NOT_FOUND", "set_dataset did not execute in post-present");

        // studio.app.quit respects unsaved state unless force=true.
        require(error_code(call("studio.app.quit", {{"force", "yes"}})) == "INVALID_REQUEST",
                "malformed quit force accepted");
        app.project_results_dirty = true;
        require(error_code(call("studio.app.quit")) == "CONFIRMATION_REQUIRED" && !app.close_approved,
                "quit ignored unsaved changes");
        require(ok(call("studio.app.quit", {{"force", true}})) && app.close_approved,
                "forced quit failed");
        app.close_approved = false;
        app.project_results_dirty = false;
        require(ok(call("studio.app.quit")) && app.close_approved,
                "clean quit failed");

        // Conditional write (if_revision) guards against lost updates.
        const std::uint64_t current_rev = bus.revision();
        {
            const int before_iters = app.settings.iterations;
            auto stale = bus.submit(
                "studio.params.patch", {{"patch", {{"iterations", before_iters + 5}}}},
                "test", "rev-stale", current_rev + 99);
            bus.pump_main_thread(app);
            require(error_code(stale.get()) == "REVISION_MISMATCH" &&
                    app.settings.iterations == before_iters,
                    "stale if_revision modified settings");

            auto matched = bus.submit(
                "studio.params.patch", {{"patch", {{"iterations", before_iters + 5}}}},
                "test", "rev-ok", current_rev);
            bus.pump_main_thread(app);
            require(ok(matched.get()) && app.settings.iterations == before_iters + 5,
                    "matching if_revision failed");
        }

        // Capture enforces the same overwrite policy as save/export.
        const auto existing_png = folder / "existing_capture.png";
        {
            std::ofstream out(existing_png, std::ios::binary);
            out << "stub";
        }
        require(error_code(call("studio.view.capture", {{"path", editor::path_to_utf8(existing_png)}})) == "ALREADY_EXISTS",
                "capture overwrote existing PNG without overwrite=true");

        // Audit log persists JSONL records for write commands.
        const auto audit_file = folder / "audit.jsonl";
        bus.set_audit_log_path(audit_file);
        require(ok(call("studio.params.patch", {{"patch", {{"iterations", 42}}}}, "audit-1")),
                "audited patch failed");
        {
            std::ifstream audit_in(audit_file);
            std::string audit_line;
            require(static_cast<bool>(std::getline(audit_in, audit_line)), "audit log is empty");
            const json parsed = json::parse(audit_line);
            require(parsed.value("method", "") == "studio.params.patch" &&
                    parsed.value("client", "") == "test" &&
                    parsed.value("request_id", "") == "audit-1" &&
                    parsed.value("ok", false),
                    "audit log entry malformed");
        }

        // Event ring-buffer overflow signals truncation and resync_required.
        for (int i = 0; i < 2005; ++i) {
            bus.push_event("test.tick", {{"i", i}});
        }
        const json gapped = bus.events_since(1);
        require(gapped.value("truncated", false) && gapped.value("resync_required", false) &&
                gapped.value("earliest_id", std::uint64_t{0}) > 2,
                "overflowed event cursor did not signal truncation");
        const std::uint64_t latest_id = gapped.value("latest_id", std::uint64_t{0});
        const json caught_up = bus.events_since(latest_id);
        require(!caught_up.value("truncated", true) && !caught_up.value("resync_required", true) &&
                caught_up["events"].empty(),
                "current event cursor reported unexpected gap");
        const json future_cursor = bus.events_since(latest_id + 10);
        require(future_cursor.value("resync_required", false),
                "future event cursor did not request resync");

        auto pending = bus.submit("studio.ping", json::object(), "test");
        bus.stop();
        require(error_code(pending.get()) == "SHUTDOWN", "shutdown left an unresolved command");
        std::error_code cleanup_error;
        std::filesystem::remove_all(folder, cleanup_error);
        std::cout << "Studio control contracts passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        std::error_code cleanup_error;
        std::filesystem::remove_all(folder, cleanup_error);
        return 1;
    }
}
