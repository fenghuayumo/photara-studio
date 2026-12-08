#include "control/control_protocol.hpp"

#include "core/version.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace {

using nlohmann::json;
using editor::control::failure;
using editor::control::ok;

#if defined(_WIN32)
using Socket = SOCKET;
inline constexpr Socket k_invalid_socket = INVALID_SOCKET;
#else
using Socket = int;
inline constexpr Socket k_invalid_socket = -1;
#endif

constexpr int k_exit_ok = 0;
constexpr int k_exit_command = 2;
constexpr int k_exit_connection = 3;
constexpr int k_exit_usage = 4;
constexpr int k_exit_timeout = 5;

struct Options {
    bool json_output{};
    bool json_lines{};
    std::string client{"photara-ctl"};
    std::string url;
    std::string token;
    std::string project;
    std::string request_id;
    long long pid{};
    std::optional<std::uint64_t> if_revision;
    std::string parse_error;
    std::vector<std::string> args;
};

struct Discovery {
    long long pid{};
    std::string session_id;
    std::string url;
    std::string token;
    std::string version;
    long long started_at_ms{};
    std::filesystem::path file;
};

struct HttpResponse {
    int status{};
    std::string body;
};

void close_socket(const Socket socket) {
#if defined(_WIN32)
    closesocket(socket);
#else
    close(socket);
#endif
}

bool send_all(const Socket socket, const char* data, std::size_t size) {
    while (size > 0) {
#if defined(_WIN32)
        const int sent = send(socket, data, static_cast<int>(size), 0);
#else
        const auto sent = send(socket, data, size, 0);
#endif
        if (sent <= 0) return false;
        data += sent;
        size -= static_cast<std::size_t>(sent);
    }
    return true;
}

std::filesystem::path discovery_dir() {
    if (const char* override_dir = std::getenv("PHOTARA_CONTROL_DIR");
        override_dir != nullptr && override_dir[0] != '\0')
        return std::filesystem::path(override_dir);
#if defined(_WIN32)
    if (const char* appdata = std::getenv("APPDATA");
        appdata != nullptr && appdata[0] != '\0')
        return std::filesystem::path(appdata) / "Photara" / "control";
    if (const char* local = std::getenv("LOCALAPPDATA");
        local != nullptr && local[0] != '\0')
        return std::filesystem::path(local) / "Photara" / "control";
#else
    if (const char* config = std::getenv("XDG_CONFIG_HOME");
        config != nullptr && config[0] != '\0')
        return std::filesystem::path(config) / "Photara" / "control";
    if (const char* home = std::getenv("HOME");
        home != nullptr && home[0] != '\0')
        return std::filesystem::path(home) / ".config" / "Photara" / "control";
#endif
    return std::filesystem::current_path() / "photara-control";
}

bool parse_url(
    const std::string& url, std::string& host, std::uint16_t& port) {
    const std::string prefix = "http://";
    if (url.rfind(prefix, 0) != 0) return false;
    const std::string rest = url.substr(prefix.size());
    const std::size_t slash = rest.find('/');
    const std::string authority =
        slash == std::string::npos ? rest : rest.substr(0, slash);
    const std::size_t colon = authority.rfind(':');
    if (colon == std::string::npos) {
        host = authority;
        port = 80;
    } else {
        host = authority.substr(0, colon);
        try {
            port = static_cast<std::uint16_t>(
                std::stoi(authority.substr(colon + 1)));
        } catch (...) {
            return false;
        }
    }
    return !host.empty() && port != 0;
}

HttpResponse http_request(
    const std::string& host, const std::uint16_t port,
    const std::string& method, const std::string& path,
    const std::string& token, const std::string& body,
    const int timeout_seconds = 10) {
    HttpResponse response;
    const Socket socket = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (socket == k_invalid_socket) return response;
#if defined(_WIN32)
    const DWORD timeout_ms =
        static_cast<DWORD>(std::max(1, timeout_seconds) * 1000);
    setsockopt(
        socket, SOL_SOCKET, SO_RCVTIMEO,
        reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
    setsockopt(
        socket, SOL_SOCKET, SO_SNDTIMEO,
        reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
#else
    timeval timeout{};
    timeout.tv_sec = std::max(1, timeout_seconds);
    setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
    setsockopt(socket, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout));
#endif
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    if (inet_pton(AF_INET, host.c_str(), &address.sin_addr) != 1) {
        close_socket(socket);
        return response;
    }
    if (connect(
            socket, reinterpret_cast<sockaddr*>(&address),
            sizeof(address)) != 0) {
        close_socket(socket);
        return response;
    }
    std::string request =
        method + " " + path + " HTTP/1.1\r\nHost: " + host + ":" +
        std::to_string(port) + "\r\nConnection: close\r\n";
    if (!token.empty())
        request += "Authorization: Bearer " + token + "\r\n";
    if (!body.empty()) {
        request += "Content-Type: application/json\r\nContent-Length: " +
                   std::to_string(body.size()) + "\r\n";
    }
    request += "\r\n";
    if (!body.empty()) request += body;
    if (!send_all(socket, request.data(), request.size())) {
        close_socket(socket);
        return response;
    }
    std::string raw;
    std::array<char, 8192> chunk{};
    while (true) {
#if defined(_WIN32)
        const int received =
            recv(socket, chunk.data(), static_cast<int>(chunk.size()), 0);
#else
        const auto received = recv(socket, chunk.data(), chunk.size(), 0);
#endif
        if (received <= 0) break;
        raw.append(chunk.data(), static_cast<std::size_t>(received));
    }
    close_socket(socket);
    const std::size_t header_end = raw.find("\r\n\r\n");
    if (header_end == std::string::npos) return response;
    std::istringstream header_stream(raw.substr(0, header_end));
    std::string status_line;
    std::getline(header_stream, status_line);
    std::istringstream status_stream(status_line);
    std::string version;
    status_stream >> version >> response.status;
    response.body = raw.substr(header_end + 4);
    return response;
}

bool is_number(const std::string& text) {
    if (text.empty()) return false;
    char* end = nullptr;
    std::strtod(text.c_str(), &end);
    return end != nullptr && *end == '\0';
}

json parse_value(const std::string& text) {
    if (text == "true") return true;
    if (text == "false") return false;
    if (text == "null") return nullptr;
    if (is_number(text)) {
        if (text.find_first_of(".eE") != std::string::npos)
            return std::stod(text);
        try {
            return std::stoll(text);
        } catch (...) {
            return std::stod(text);
        }
    }
    if (text.size() >= 2 && text.front() == '"' && text.back() == '"') {
        try {
            const json parsed = json::parse(text);
            if (parsed.is_string()) return parsed;
        } catch (...) {
        }
    }
    if (!text.empty() && text.front() == '[') {
        try {
            return json::parse(text);
        } catch (...) {
        }
    }
    return text;
}

void print_json(const json& value, const bool pretty) {
    std::cout << (pretty ? value.dump(2) : value.dump()) << '\n';
}

int print_failure(const json& value) {
    if (value.contains("error") && value["error"].is_object()) {
        const json& error = value["error"];
        std::cerr << "error: " << error.value("code", "INTERNAL") << ": "
                  << error.value("message", "Unknown error") << '\n';
    } else {
        std::cerr << "error: " << value.dump() << '\n';
    }
    return k_exit_command;
}

int emit_error(
    const Options& options, const std::string& code,
    const std::string& message, const int exit_code,
    json details = json::object()) {
    const json payload = failure(code, message, std::move(details));
    if (options.json_output) {
        print_json(payload, !options.json_lines);
    } else {
        print_failure(payload);
    }
    return exit_code;
}

std::string path_to_utf8(const std::filesystem::path& path) {
    const auto u8 = path.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path current_executable_path() {
#if defined(_WIN32)
    std::wstring buffer(4096, L'\0');
    const DWORD size = GetModuleFileNameW(
        nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (size > 0 && size < buffer.size()) {
        buffer.resize(size);
        return std::filesystem::path(buffer);
    }
#elif defined(__APPLE__)
    std::uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size > 0) {
        std::string buffer(size, '\0');
        if (_NSGetExecutablePath(buffer.data(), &size) == 0)
            return std::filesystem::path(buffer.c_str());
    }
#else
    std::error_code error;
    const auto resolved = std::filesystem::read_symlink("/proc/self/exe", error);
    if (!error) return resolved;
#endif
    return {};
}

std::filesystem::path resolve_studio_executable(const std::string& explicit_path) {
    std::error_code error;
    if (!explicit_path.empty()) {
        const auto candidate = std::filesystem::path(explicit_path);
        if (std::filesystem::is_regular_file(candidate, error))
            return std::filesystem::weakly_canonical(candidate, error);
        return {};
    }
    if (const char* env_studio = std::getenv("PHOTARA_STUDIO");
        env_studio != nullptr && env_studio[0] != '\0') {
        const auto candidate = std::filesystem::path(env_studio);
        if (std::filesystem::is_regular_file(candidate, error))
            return std::filesystem::weakly_canonical(candidate, error);
    }
    const auto self = std::filesystem::canonical(current_executable_path(), error);
    if (!self.empty()) {
#if defined(_WIN32)
        const std::filesystem::path sibling = self.parent_path() / "photara_studio.exe";
#else
#if defined(__APPLE__)
        const auto launcher = self.parent_path() / "PhotaraLauncher";
        if (std::filesystem::is_regular_file(launcher, error)) return launcher;
#endif
        const std::filesystem::path sibling = self.parent_path() / "photara_studio";
#endif
        if (std::filesystem::is_regular_file(sibling, error))
            return std::filesystem::weakly_canonical(sibling, error);
    }
    return {};
}

#if defined(_WIN32)
std::wstring utf8_to_wide(const std::string& text) {
    if (text.empty()) return {};
    const int size = MultiByteToWideChar(
        CP_UTF8, 0, text.data(), static_cast<int>(text.size()), nullptr, 0);
    if (size <= 0) return {};
    std::wstring wide(static_cast<std::size_t>(size), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, text.data(), static_cast<int>(text.size()),
        wide.data(), size);
    return wide;
}

std::wstring quote_windows_arg(const std::wstring& arg) {
    if (!arg.empty() && arg.find_first_of(L" \t\n\v\"") == std::wstring::npos)
        return arg;
    std::wstring result = L"\"";
    std::size_t backslashes = 0;
    for (const wchar_t ch : arg) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            result.append(backslashes * 2 + 1, L'\\');
            result.push_back(L'"');
            backslashes = 0;
        } else {
            result.append(backslashes, L'\\');
            result.push_back(ch);
            backslashes = 0;
        }
    }
    result.append(backslashes * 2, L'\\');
    result.push_back(L'"');
    return result;
}

bool equals_ascii_ci(const std::wstring& a, const std::wstring& b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const wchar_t ca = (a[i] >= L'A' && a[i] <= L'Z') ? static_cast<wchar_t>(a[i] + 32) : a[i];
        const wchar_t cb = (b[i] >= L'A' && b[i] <= L'Z') ? static_cast<wchar_t>(b[i] + 32) : b[i];
        if (ca != cb) return false;
    }
    return true;
}

std::vector<wchar_t> build_windows_environment_with_allowed_roots(
    const std::vector<std::string>& extra_roots) {
    std::vector<std::wstring> entries;
    std::wstring existing_roots;
    if (LPWCH raw = GetEnvironmentStringsW()) {
        const wchar_t* cursor = raw;
        while (*cursor != L'\0') {
            const std::wstring entry(cursor);
            cursor += entry.size() + 1;
            const std::size_t equals = entry.find(L'=');
            if (equals != std::wstring::npos && equals > 0 &&
                equals_ascii_ci(entry.substr(0, equals), L"PHOTARA_CONTROL_ALLOWED_ROOTS")) {
                existing_roots = entry.substr(equals + 1);
            } else {
                entries.push_back(entry);
            }
        }
        FreeEnvironmentStringsW(raw);
    }
    std::wstring merged = existing_roots;
    for (const std::string& root : extra_roots) {
        if (root.empty()) continue;
        if (!merged.empty() && merged.back() != L';') merged.push_back(L';');
        merged += utf8_to_wide(root);
    }
    entries.push_back(L"PHOTARA_CONTROL_ALLOWED_ROOTS=" + merged);
    std::vector<wchar_t> block;
    for (const std::wstring& entry : entries) {
        block.insert(block.end(), entry.begin(), entry.end());
        block.push_back(L'\0');
    }
    block.push_back(L'\0');
    return block;
}

struct SpawnedProcess {
    long long pid{};
    HANDLE handle{nullptr};

    bool exited(int& exit_code) const {
        if (!handle) return false;
        DWORD code = 0;
        if (!GetExitCodeProcess(handle, &code)) return false;
        if (code == STILL_ACTIVE) return false;
        exit_code = static_cast<int>(code);
        return true;
    }
    void close() {
        if (handle) {
            CloseHandle(handle);
            handle = nullptr;
        }
    }
    ~SpawnedProcess() { close(); }
};

bool spawn_detached_studio(
    const std::filesystem::path& studio_path,
    const std::uint16_t port,
    const std::vector<std::string>& extra_roots,
    SpawnedProcess& out,
    std::string& error) {
    std::vector<std::wstring> args;
    args.push_back(studio_path.wstring());
    args.push_back(L"--enable-agent-control");
    if (port != 0) {
        args.push_back(L"--agent-control-port");
        args.push_back(std::to_wstring(port));
    }
    std::wstring cmdline;
    for (std::size_t i = 0; i < args.size(); ++i) {
        if (i > 0) cmdline.push_back(L' ');
        cmdline += quote_windows_arg(args[i]);
    }
    std::vector<wchar_t> cmd_buffer(cmdline.begin(), cmdline.end());
    cmd_buffer.push_back(L'\0');

    std::vector<wchar_t> env_block;
    LPVOID env_ptr = nullptr;
    DWORD flags = CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS;
    if (!extra_roots.empty()) {
        env_block = build_windows_environment_with_allowed_roots(extra_roots);
        env_ptr = env_block.data();
        flags |= CREATE_UNICODE_ENVIRONMENT;
    }

    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION info{};
    const std::wstring workdir = studio_path.parent_path().wstring();
    const BOOL created = CreateProcessW(
        studio_path.c_str(),
        cmd_buffer.data(),
        nullptr,
        nullptr,
        FALSE,
        flags,
        env_ptr,
        workdir.empty() ? nullptr : workdir.c_str(),
        &startup,
        &info);
    if (!created) {
        error = "CreateProcessW failed with Win32 error " +
                std::to_string(GetLastError());
        return false;
    }
    CloseHandle(info.hThread);
    out.pid = static_cast<long long>(info.dwProcessId);
    out.handle = info.hProcess;
    return true;
}
#else
struct SpawnedProcess {
    long long pid{};

    bool exited(int& exit_code) const {
        if (pid <= 0) return false;
        int status = 0;
        const pid_t result = waitpid(static_cast<pid_t>(pid), &status, WNOHANG);
        if (result == static_cast<pid_t>(pid)) {
            exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            return true;
        }
        return false;
    }
    void close() {}
};

bool spawn_detached_studio(
    const std::filesystem::path& studio_path,
    const std::uint16_t port,
    const std::vector<std::string>& extra_roots,
    SpawnedProcess& out,
    std::string& error) {
    const pid_t child = fork();
    if (child < 0) {
        error = "fork() failed";
        return false;
    }
    if (child == 0) {
        setsid();
        const int devnull = open("/dev/null", O_RDWR);
        if (devnull >= 0) {
            dup2(devnull, STDIN_FILENO);
            dup2(devnull, STDOUT_FILENO);
            dup2(devnull, STDERR_FILENO);
            if (devnull > STDERR_FILENO) close(devnull);
        }
        if (!extra_roots.empty()) {
            std::string merged;
            if (const char* current = std::getenv("PHOTARA_CONTROL_ALLOWED_ROOTS");
                current != nullptr && current[0] != '\0')
                merged = current;
            for (const std::string& root : extra_roots) {
                if (root.empty()) continue;
                if (!merged.empty() && merged.back() != ';') merged.push_back(';');
                merged += root;
            }
            setenv("PHOTARA_CONTROL_ALLOWED_ROOTS", merged.c_str(), 1);
        }
        const std::string workdir = studio_path.parent_path().string();
        if (!workdir.empty()) {
            if (chdir(workdir.c_str()) != 0) {}
        }
        std::vector<std::string> storage;
        storage.push_back(studio_path.string());
        storage.push_back("--enable-agent-control");
        if (port != 0) {
            storage.push_back("--agent-control-port");
            storage.push_back(std::to_string(port));
        }
        std::vector<char*> argv;
        argv.reserve(storage.size() + 1);
        for (std::string& item : storage) argv.push_back(item.data());
        argv.push_back(nullptr);
        execv(studio_path.c_str(), argv.data());
        _exit(127);
    }
    out.pid = static_cast<long long>(child);
    return true;
}
#endif

std::vector<Discovery> load_discoveries() {
    std::vector<Discovery> discoveries;
    std::error_code error;
    if (!std::filesystem::is_directory(discovery_dir(), error))
        return discoveries;
    for (const auto& entry :
         std::filesystem::directory_iterator(discovery_dir(), error)) {
        if (error || !entry.is_regular_file()) continue;
        if (entry.path().extension() != ".json") continue;
        std::ifstream input(entry.path());
        if (!input) continue;
        json value;
        try {
            input >> value;
        } catch (...) {
            continue;
        }
        Discovery discovery;
        discovery.pid = value.value("pid", 0LL);
        discovery.session_id = value.value("session_id", std::string{});
        discovery.url = value.value("url", std::string{});
        discovery.token = value.value("token", std::string{});
        discovery.version = value.value("version", std::string{});
        discovery.started_at_ms = value.value("started_at_ms", 0LL);
        discovery.file = entry.path();
        if (!discovery.url.empty() && !discovery.token.empty())
            discoveries.push_back(std::move(discovery));
    }
    std::sort(
        discoveries.begin(), discoveries.end(),
        [](const Discovery& a, const Discovery& b) {
            return a.started_at_ms > b.started_at_ms;
        });
    return discoveries;
}

bool discover(
    const Options& options, Discovery& selected, std::string& error) {
    if (!options.url.empty()) {
        selected.url = options.url;
        selected.token = options.token;
        if (selected.token.empty()) {
            error = "--url requires --token";
            return false;
        }
        return true;
    }
    const auto discoveries = load_discoveries();
    if (discoveries.empty()) {
        error =
            "No running Photara Studio control found. Start Studio with "
            "--enable-agent-control.";
        return false;
    }
    for (const Discovery& candidate : discoveries) {
        if (options.pid != 0 && candidate.pid != options.pid) continue;
        std::string host;
        std::uint16_t port = 0;
        if (!parse_url(candidate.url, host, port)) continue;
        const HttpResponse response =
            http_request(host, port, "GET", "/v1/health", candidate.token, "");
        if (response.status != 200) continue;
        if (!options.project.empty()) {
            const json body{
                {"jsonrpc", "2.0"},
                {"id", 1},
                {"method", "studio.get_state"},
                {"params", json::object()},
                {"client", options.client},
            };
            const HttpResponse state =
                http_request(host, port, "POST", "/v1/rpc", candidate.token,
                             body.dump());
            if (state.status != 200) continue;
            try {
                const json parsed = json::parse(state.body);
                const std::string path =
                    parsed["result"]["project"]["path"].get<std::string>();
                const std::filesystem::path requested =
                    std::filesystem::path(options.project).lexically_normal();
                const std::filesystem::path actual =
                    std::filesystem::path(path).lexically_normal();
                if (requested != actual) continue;
            } catch (...) {
                continue;
            }
        }
        selected = candidate;
        return true;
    }
    error = "No matching running Photara Studio instance found";
    return false;
}

json rpc(
    const Discovery& discovery, const Options& options,
    const std::string& method, const json& params, std::string& error) {
    std::string host;
    std::uint16_t port = 0;
    if (!parse_url(discovery.url, host, port)) {
        error = "Invalid discovery URL";
        return failure("CONNECTION", error);
    }
    static std::uint64_t next_id = 1;
    json request{
        {"jsonrpc", "2.0"},
        {"id", next_id++},
        {"method", method},
        {"params", params},
        {"client", options.client},
    };
    if (!discovery.session_id.empty()) request["session_id"] = discovery.session_id;
    const bool read_only = method == "studio.ping" || method == "studio.get_state" ||
        method == "studio.job.status" || method == "studio.params.describe" ||
        method == "studio.inspect.logs";
    if (!read_only) {
        static const std::string invocation_prefix =
            "ctl_" + std::to_string(std::random_device{}()) + "_" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        static std::uint64_t next_request_seq = 1;
        request["request_id"] = options.request_id.empty()
            ? invocation_prefix + "_" + std::to_string(next_request_seq++)
            : options.request_id;
        if (options.if_revision.has_value())
            request["if_revision"] = *options.if_revision;
    }
    const HttpResponse response = http_request(
        host, port, "POST", "/v1/rpc", discovery.token, request.dump());
    if (response.status == 0) {
        error = "Cannot connect to Photara Studio";
        return failure("CONNECTION", error);
    }
    if (response.status != 200) {
        error = "HTTP " + std::to_string(response.status);
        try {
            const json parsed = json::parse(response.body);
            if (parsed.contains("error")) {
                json result = parsed;
                if (request.contains("request_id")) {
                    result["error"]["details"]["request_id"] = request["request_id"];
                    result["error"]["details"]["client"] = options.client;
                    result["error"]["details"]["session_id"] = discovery.session_id;
                }
                return result;
            }
        } catch (...) {
        }
        return failure("CONNECTION", error);
    }
    try {
        const json parsed = json::parse(response.body);
        if (parsed.contains("result")) return parsed["result"];
        if (parsed.contains("error")) return parsed;
        return failure("INTERNAL", "Malformed JSON-RPC response");
    } catch (const std::exception& parse_error) {
        error = parse_error.what();
        return failure("INTERNAL", "Malformed JSON-RPC response");
    }
}

void print_state_human(const json& result) {
    const json& project = result["project"];
    std::cout << "Studio " << result.value("version", "?")
              << "  session " << result.value("session_id", "")
              << "  revision " << result.value("revision", 0) << '\n';
    if (project["path"].is_string())
        std::cout << "Project: " << project["path"].get<std::string>() << '\n';
    else
        std::cout << "Project: (none)\n";
    if (project["images"].is_string())
        std::cout << "Images:  " << project["images"].get<std::string>() << '\n';
    const json& job = result["job"];
    std::cout << "Job: " << job.value("kind", "none")
              << "  stage=" << job.value("stage", "idle")
              << "  running=" << job.value("running", false)
              << "  preparing=" << job.value("preparing", false);
    if (job["fraction"].is_number())
        std::cout << "  progress=" << job["fraction"].get<double>();
    std::cout << '\n';
    const json& artifacts = result["artifacts"];
    std::cout << "Artifacts:";
    for (const char* name :
         {"sparse", "asfm", "mvs", "splat", "mesh", "texture"})
        if (artifacts.value(name, false)) std::cout << ' ' << name;
    std::cout << '\n';
    const json& actions = result["actions"];
    std::cout << "Available:";
    for (auto it = actions.begin(); it != actions.end(); ++it) {
        if (it.value().value("available", false))
            std::cout << ' ' << it.key();
    }
    std::cout << '\n';
    if (result.contains("message") && result["message"].contains("text"))
        std::cout << "Message: "
                  << result["message"]["text"].get<std::string>() << '\n';
}

void print_job_human(const json& job) {
    std::cout << "Job: " << job.value("kind", "none")
              << "  stage=" << job.value("stage", "idle")
              << "  running=" << job.value("running", false)
              << "  paused=" << job.value("paused", false)
              << "  preparing=" << job.value("preparing", false);
    if (job["fraction"].is_number())
        std::cout << "  progress=" << job["fraction"].get<double>();
    if (job["eta_seconds"].is_number())
        std::cout << "  eta_s=" << job["eta_seconds"].get<double>();
    std::cout << '\n';
    if (job.contains("training") && job["training"].value("valid", false)) {
        const json& training = job["training"];
        std::cout << "Training: iteration "
                  << training.value("iteration", 0) << '/'
                  << training.value("total_iterations", 0)
                  << "  gaussians=" << training.value("gaussians", 0)
                  << "  loss=" << training.value("loss", 0.0) << '\n';
    }
}

void print_schema_human(const json& result) {
    for (const json& group : result["groups"]) {
        std::cout << '[' << group.value("id", "") << "] "
                  << group.value("label", "") << '\n';
        for (const json& field : group["fields"]) {
            std::cout << "  " << field.value("name", "") << " ("
                      << field.value("type", "") << ')';
            if (field.contains("default"))
                std::cout << " default=" << field["default"];
            if (field.contains("values"))
                std::cout << " values=" << field["values"];
            std::cout << '\n';
        }
    }
}

std::pair<std::string, json> parse_assignment(const std::string& text) {
    const std::size_t equals = text.find('=');
    if (equals == std::string::npos)
        return {text, json(true)};
    return {text.substr(0, equals), parse_value(text.substr(equals + 1))};
}

Options parse_options(const int argc, char** argv) {
    Options options;
    if (const char* client = std::getenv("PHOTARA_CLIENT");
        client != nullptr && client[0] != '\0')
        options.client = client;
    bool pid_set = false;
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index] != nullptr ? argv[index] : "";
        const auto next = [&]() -> std::string {
            if (index + 1 >= argc) return {};
            return argv[++index] != nullptr ? argv[index] : "";
        };
        if (argument == "--json") {
            options.json_output = true;
        } else if (argument == "--jsonl") {
            options.json_output = true;
            options.json_lines = true;
        } else if (argument == "--client") {
            options.client = next();
        } else if (argument == "--url") {
            options.url = next();
        } else if (argument == "--token") {
            options.token = next();
        } else if (argument == "--project") {
            options.project = next();
        } else if (argument == "--request-id") {
            options.request_id = next();
        } else if (argument == "--pid") {
            const std::string raw = next();
            try {
                std::size_t used = 0;
                const long long parsed = std::stoll(raw, &used);
                if (raw.empty() || used != raw.size() || parsed <= 0)
                    options.parse_error = "--pid must be a positive integer";
                else {
                    options.pid = parsed;
                    pid_set = true;
                }
            } catch (...) {
                options.parse_error = "--pid must be a positive integer";
            }
        } else if (argument == "--if-revision") {
            const std::string raw = next();
            if (raw.empty() || raw.front() == '-') {
                options.parse_error = "--if-revision must be a non-negative integer";
            } else {
                try {
                    std::size_t used = 0;
                    const std::uint64_t parsed = std::stoull(raw, &used);
                    if (used != raw.size())
                        options.parse_error = "--if-revision must be a non-negative integer";
                    else
                        options.if_revision = parsed;
                } catch (...) {
                    options.parse_error = "--if-revision must be a non-negative integer";
                }
            }
        } else {
            options.args.push_back(argument);
        }
    }
    if (!pid_set && options.url.empty() && options.project.empty()) {
        if (const char* env_pid = std::getenv("PHOTARA_STUDIO_PID");
            env_pid != nullptr && env_pid[0] != '\0') {
            try {
                const long long parsed = std::stoll(env_pid);
                if (parsed > 0) options.pid = parsed;
            } catch (...) {
            }
        }
    }
    return options;
}

json describe_cli_json() {
    return json{
        {"ok", true},
        {"name", "photara-ctl"},
        {"version", PHOTARA_VERSION},
        {"protocol_version", editor::control::k_schema_version},
        {"exit_codes", {
            {"0", "success"},
            {"2", "command_or_job_failed"},
            {"3", "discovery_or_connection_failed"},
            {"4", "usage_error"},
            {"5", "wait_timeout"},
        }},
        {"environment", {
            {"PHOTARA_STUDIO", "Path to photara_studio executable for launch (defaults to sibling of photara-ctl)"},
            {"PHOTARA_STUDIO_PID", "Default Studio PID when --pid/--url/--project are omitted"},
            {"PHOTARA_CONTROL_DIR", "Directory storing <PID>.json discovery files"},
            {"PHOTARA_CONTROL_ALLOWED_ROOTS", "Semicolon-separated output roots allowed for save/capture/export"},
            {"PHOTARA_CLIENT", "Default client name recorded on RPC requests"},
        }},
        {"global_options", json::array({
            {{"flag", "--json"}, {"description", "Emit machine-readable JSON on stdout (including errors)"}},
            {{"flag", "--jsonl"}, {"description", "Emit compact single-line JSON"}},
            {{"flag", "--pid PID"}, {"description", "Target a specific Studio PID (or set PHOTARA_STUDIO_PID)"}},
            {{"flag", "--project PATH"}, {"description", "Target the instance with this open project path"}},
            {{"flag", "--url URL"}, {"description", "Explicit Studio control URL (requires --token)"}},
            {{"flag", "--token TOKEN"}, {"description", "Explicit bearer token for --url"}},
            {{"flag", "--client NAME"}, {"description", "Client identifier for deduplication and auditing"}},
            {{"flag", "--request-id ID"}, {"description", "Explicit idempotency key for write commands"}},
            {{"flag", "--if-revision N"}, {"description", "Optimistic concurrency guard; fail with REVISION_MISMATCH if state changed"}},
        })},
        {"commands", json::array({
            {{"command", "describe"}, {"requires_studio", false}, {"usage", "photara-ctl describe [--json]"},
             {"description", "Emit CLI capabilities, exit codes, environment variables and workflow hints"}},
            {{"command", "instances"}, {"requires_studio", false}, {"usage", "photara-ctl instances [--prune] [--json]"},
             {"description", "List discovered Studio instances with reachability/project/job summary; --prune removes stale files"}},
            {{"command", "launch"}, {"requires_studio", false},
             {"usage", "photara-ctl launch [--studio PATH] [--port PORT] [--allow-root DIR]... [--reuse] [--open PATH | --source PATH | --dataset PATH] [--discard-unsaved] [--timeout SECONDS] [--json]"},
             {"description", "Launch Photara Studio detached with --enable-agent-control, wait until ready and return pid/session/url"}},
            {{"command", "quit"}, {"requires_studio", true},
             {"usage", "photara-ctl quit [--force] [--wait|--no-wait] [--timeout SECONDS] [--json]"},
             {"description", "Gracefully close Studio and wait for shutdown; --force stops active jobs and discards unsaved changes"}},
            {{"command", "doctor"}, {"requires_studio", true}, {"usage", "photara-ctl doctor [--json]"},
             {"description", "Ping Studio and return version, session and state snapshot"}},
            {{"command", "state"}, {"requires_studio", true}, {"usage", "photara-ctl state [--json]"},
             {"description", "Return full Studio state snapshot (project, capabilities, artifacts, job, actions, view, settings)"}},
            {{"command", "schema"}, {"requires_studio", true}, {"usage", "photara-ctl schema [--json]"},
             {"description", "Return parameter schema (names, types, bounds, defaults, enums)"}},
            {{"command", "params get"}, {"requires_studio", true}, {"usage", "photara-ctl params get [key...] [--json]"},
             {"description", "Read all settings or specific parameter keys"}},
            {{"command", "params set"}, {"requires_studio", true}, {"usage", "photara-ctl params set key=value... [--json]"},
             {"description", "Atomically validate and apply reconstruction parameters while idle"}},
            {{"command", "project open"}, {"requires_studio", true}, {"usage", "photara-ctl project open <path> [--discard-unsaved] [--json]"},
             {"description", "Open an existing .ascan project or workspace directory"}},
            {{"command", "project set-source"}, {"requires_studio", true}, {"usage", "photara-ctl project set-source <path> [--discard-unsaved] [--json]"},
             {"description", "Attach an image directory or video input for SfM + reconstruction"}},
            {{"command", "project set-dataset"}, {"requires_studio", true}, {"usage", "photara-ctl project set-dataset <path> [--discard-unsaved] [--json]"},
             {"description", "Attach an external COLMAP/RealityCapture/OpenMVS dataset to train without SfM"}},
            {{"command", "project save"}, {"requires_studio", true}, {"usage", "photara-ctl project save [path] [--overwrite] [--json]"},
             {"description", "Save current project to .ascan"}},
            {{"command", "job start"}, {"requires_studio", true},
             {"usage", "photara-ctl job start <align|train|resume_training|dense|texture|export_sfm> [--dry-run] [--wait] [--timeout SECONDS] [--json]"},
             {"description", "Start a reconstruction stage; --wait blocks until completion or timeout (exit 5)"}},
            {{"command", "job status"}, {"requires_studio", true}, {"usage", "photara-ctl job status [--op OP] [--json]"},
             {"description", "Inspect active or historical operation status"}},
            {{"command", "job wait"}, {"requires_studio", true}, {"usage", "photara-ctl job wait [--op OP] [--timeout SECONDS] [--json]"},
             {"description", "Wait for an operation or background splat export to finish (exit 5 on timeout)"}},
            {{"command", "job pause|resume|stop"}, {"requires_studio", true}, {"usage", "photara-ctl job <pause|resume|stop> [--json]"},
             {"description", "Control the active Studio job"}},
            {{"command", "quality"}, {"requires_studio", true}, {"usage", "photara-ctl quality [--json]"},
             {"description", "Evaluate alignment and latest training metrics against quality thresholds"}},
            {{"command", "view set"}, {"requires_studio", true}, {"usage", "photara-ctl view set key=value... [--json]"},
             {"description", "Update viewport camera, projection, visualization mode, channel or workspace"}},
            {{"command", "capture"}, {"requires_studio", true}, {"usage", "photara-ctl capture --out PATH [--max-long-edge N] [--overwrite] [--json]"},
             {"description", "Capture rendered preview pixels to an allowed PNG path"}},
            {{"command", "edit"}, {"requires_studio", true}, {"usage", "photara-ctl edit <select_all|clear_selection|invert_selection|delete_selected|undo|redo> [--json]"},
             {"description", "Apply a splat viewport edit action"}},
            {{"command", "export model"}, {"requires_studio", true},
             {"usage", "photara-ctl export model --out PATH [--format ply|sog|sog-xt|spz|glb] [--sh-degree N] [--overwrite] [--wait] [--timeout SECONDS] [--json]"},
             {"description", "Export trained Gaussian model; --wait waits for asynchronous exports to finish"}},
            {{"command", "export mesh"}, {"requires_studio", true},
             {"usage", "photara-ctl export mesh --out PATH [--format ply|obj|glb] [--include-texture] [--overwrite] [--json]"},
             {"description", "Export reconstructed mesh"}},
            {{"command", "inspect logs"}, {"requires_studio", true}, {"usage", "photara-ctl inspect logs [--limit N] [--json]"},
             {"description", "Read recent Studio console log lines"}},
            {{"command", "window open"}, {"requires_studio", true}, {"usage", "photara-ctl window open <video|mask> [--json]"},
             {"description", "Open auxiliary Studio window"}},
            {{"command", "events"}, {"requires_studio", true}, {"usage", "photara-ctl events [--since ID] [--json]"},
             {"description", "Fetch event ring-buffer entries since cursor"}},
            {{"command", "watch"}, {"requires_studio", true}, {"usage", "photara-ctl watch"},
             {"description", "Stream events as JSON lines by polling every second"}},
        })},
        {"recommended_workflow", json::array({
            "1. Launch or reuse Studio: photara-ctl --json launch --reuse --allow-root <OUT_DIR>",
            "2. Pin PID in subsequent calls: --pid <PID> (or set PHOTARA_STUDIO_PID=<PID>)",
            "3. Inspect capabilities/schema: photara-ctl --json --pid <PID> state / schema",
            "4. Attach input: project set-source <IMAGES> (or project set-dataset <DATASET>)",
            "5. Configure and run: params set iterations=30000 && job start align --wait --timeout 600 && job start train --wait --timeout 1800",
            "6. Inspect & export: quality, capture --out <PNG>, export model --out <OUT> --wait",
            "7. Clean up: photara-ctl --json --pid <PID> quit",
        })},
    };
}

void print_usage() {
    std::cout <<
        "photara-ctl " PHOTARA_VERSION "\n"
        "Control and manage Photara Studio from shells and coding agents.\n\n"
        "Usage:\n"
        "  photara-ctl describe [--json]\n"
        "  photara-ctl instances [--prune] [--json]\n"
        "  photara-ctl launch [--studio PATH] [--port PORT] [--allow-root DIR]... [--reuse]\n"
        "                     [--open PATH | --source PATH | --dataset PATH] [--discard-unsaved]\n"
        "                     [--timeout SECONDS] [--json]\n"
        "  photara-ctl quit [--force] [--wait|--no-wait] [--timeout SECONDS] [--json]\n"
        "  photara-ctl doctor [--json]\n"
        "  photara-ctl state [--json]\n"
        "  photara-ctl schema [--json]\n"
        "  photara-ctl params set key=value...\n"
        "  photara-ctl params get [key...]\n"
        "  photara-ctl job start <align|train|resume_training|dense|texture|export_sfm> [--dry-run] [--wait] [--timeout SECONDS]\n"
        "  photara-ctl job status [--op OP]\n"
        "  photara-ctl job wait [--op OP] [--timeout SECONDS]\n"
        "  photara-ctl job pause|resume|stop\n"
        "  photara-ctl inspect logs [--limit N]\n"
        "  photara-ctl capture --out PATH [--max-long-edge N] [--overwrite]\n"
        "  photara-ctl project open <path> [--discard-unsaved]\n"
        "  photara-ctl project set-source <path> [--discard-unsaved]\n"
        "  photara-ctl project set-dataset <path> [--discard-unsaved]\n"
        "  photara-ctl project save [path] [--overwrite]\n"
        "  photara-ctl view set key=value...\n"
        "  photara-ctl export model --out PATH [--format ply|sog|sog-xt|spz|glb] [--sh-degree N] [--overwrite] [--wait] [--timeout SECONDS]\n"
        "  photara-ctl export mesh --out PATH [--format ply|obj|glb] [--include-texture] [--overwrite]\n"
        "  photara-ctl edit select_all|clear_selection|invert_selection|delete_selected|undo|redo\n"
        "  photara-ctl quality\n"
        "  photara-ctl window open <video|mask>\n"
        "  photara-ctl events [--since ID]\n"
        "  photara-ctl watch\n\n"
        "Global options:\n"
        "  --url URL --token TOKEN   Connect explicitly\n"
        "  --pid PID                 Select a Studio instance (or PHOTARA_STUDIO_PID)\n"
        "  --project PATH            Select by project path\n"
        "  --client NAME             Audit client name (or PHOTARA_CLIENT)\n"
        "  --request-id ID           Deduplicate a mutation within this session\n"
        "  --if-revision N           Require exact state revision before applying a write\n"
        "  --json / --jsonl          Machine-readable output (including errors)\n";
}

bool probe_health(
    const Discovery& candidate, json& health_body, const int timeout_seconds = 2) {
    std::string host;
    std::uint16_t port = 0;
    if (!parse_url(candidate.url, host, port)) return false;
    const HttpResponse response = http_request(
        host, port, "GET", "/v1/health", candidate.token, "", timeout_seconds);
    if (response.status != 200) return false;
    try {
        health_body = json::parse(response.body);
    } catch (...) {
        health_body = json::object();
    }
    return true;
}

int handle_instances(const Options& options) {
    bool prune = false;
    for (std::size_t i = 1; i < options.args.size(); ++i) {
        if (options.args[i] == "--prune") {
            prune = true;
        } else {
            return emit_error(
                options, "INVALID_REQUEST",
                "Unknown option for instances: " + options.args[i],
                k_exit_usage);
        }
    }
    const auto discoveries = load_discoveries();
    json instances = json::array();
    json pruned = json::array();
    int reachable_count = 0;
    for (const Discovery& candidate : discoveries) {
        json health;
        const bool reachable = probe_health(candidate, health, 2);
        json item{
            {"pid", candidate.pid},
            {"session_id", candidate.session_id},
            {"url", candidate.url},
            {"version", candidate.version},
            {"started_at_ms", candidate.started_at_ms},
            {"reachable", reachable},
        };
        if (reachable) {
            ++reachable_count;
            std::string host;
            std::uint16_t port = 0;
            if (parse_url(candidate.url, host, port)) {
                const json req{
                    {"jsonrpc", "2.0"},
                    {"id", 1},
                    {"method", "studio.get_state"},
                    {"params", json::object()},
                    {"client", options.client},
                    {"session_id", candidate.session_id},
                };
                const HttpResponse resp = http_request(
                    host, port, "POST", "/v1/rpc", candidate.token, req.dump(), 2);
                if (resp.status == 200) {
                    try {
                        const json parsed = json::parse(resp.body);
                        if (parsed.contains("result") && ok(parsed["result"])) {
                            const json& state = parsed["result"];
                            item["revision"] = state.value("revision", 0);
                            if (state.contains("project") && state["project"].is_object()) {
                                item["project"] = state["project"].value("path", json(nullptr));
                                item["images"] = state["project"].value("images", json(nullptr));
                            }
                            if (state.contains("job") && state["job"].is_object()) {
                                item["job_kind"] = state["job"].value("kind", "none");
                                item["job_stage"] = state["job"].value("stage", "idle");
                                item["busy"] =
                                    state["job"].value("running", false) ||
                                    state["job"].value("preparing", false);
                            }
                        }
                    } catch (...) {
                    }
                }
            }
            instances.push_back(std::move(item));
        } else if (prune && !candidate.file.empty()) {
            std::error_code remove_error;
            if (std::filesystem::remove(candidate.file, remove_error) && !remove_error) {
                pruned.push_back({
                    {"pid", candidate.pid},
                    {"file", path_to_utf8(candidate.file)},
                });
            } else {
                instances.push_back(std::move(item));
            }
        } else {
            instances.push_back(std::move(item));
        }
    }
    const json payload{
        {"ok", true},
        {"discovery_dir", path_to_utf8(discovery_dir())},
        {"count", instances.size()},
        {"reachable_count", reachable_count},
        {"instances", instances},
        {"pruned", pruned},
    };
    if (options.json_output) {
        print_json(payload, !options.json_lines);
    } else {
        if (instances.empty()) {
            std::cout << "No Photara Studio instances found.\n";
        } else {
            for (const json& item : instances) {
                std::cout << "PID " << item.value("pid", 0LL)
                          << "  " << (item.value("reachable", false) ? "reachable" : "stale")
                          << "  " << item.value("url", "")
                          << "  v" << item.value("version", "?");
                if (item.contains("project") && item["project"].is_string())
                    std::cout << "  project=" << item["project"].get<std::string>();
                if (item.contains("job_stage") && item["job_stage"].is_string())
                    std::cout << "  job=" << item["job_stage"].get<std::string>();
                std::cout << '\n';
            }
        }
        if (!pruned.empty()) {
            std::cout << "Pruned " << pruned.size() << " stale discovery file(s).\n";
        }
    }
    return k_exit_ok;
}

int wait_for_job_completion(
    const Discovery& discovery, const Options& options,
    json params, const int timeout_seconds, json& last_out) {
    const auto begin = std::chrono::steady_clock::now();
    json last = json::object();
    bool waiting_export = false;
    while (true) {
        std::string error;
        const json reply = rpc(discovery, options, "studio.job.status", params, error);
        if (!ok(reply)) {
            if (options.json_output) print_json(reply, !options.json_lines);
            else print_failure(reply);
            return k_exit_command;
        }
        last = reply["job"];
        const auto export_state = last.value("splat_export", json::object());
        if (!params.contains("op_id") && export_state.value("running", false))
            waiting_export = true;
        // Bind to the first observed operation; never follow a newer job.
        if (!waiting_export &&
            !params.contains("op_id") && last.contains("op_id") && last["op_id"].is_string())
            params["op_id"] = last["op_id"];
        const bool active = waiting_export
            ? export_state.value("running", false)
            : last.value("running", false) ||
              last.value("preparing", false) ||
              last.value("finishing", false) ||
              export_state.value("running", false);
        if (!active) break;
        if (std::chrono::steady_clock::now() - begin >
            std::chrono::seconds(std::max(1, timeout_seconds))) {
            last["timed_out"] = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    if (waiting_export && !last.value("timed_out", false)) {
        last["last_error"] =
            last.value("splat_export", json::object()).value("error", std::string{});
        last["status"] = last["last_error"].get<std::string>().empty() ? "succeeded" : "failed";
        last["exit_code"] = last["status"] == "succeeded" ? 0 : 1;
    }
    last_out = last;
    if (options.json_output) print_json(last, !options.json_lines);
    else print_job_human(last);
    if (last.value("timed_out", false)) return k_exit_timeout;
    if (!params.contains("op_id") &&
        !last.value("splat_export", json::object()).value("error", std::string{}).empty())
        return k_exit_command;
    const std::string status = last.value("status", "idle");
    if (status == "failed" || status == "cancelled" ||
        (!last["exit_code"].is_null() && last["exit_code"].get<int>() != 0) ||
        !last.value("last_error", std::string{}).empty())
        return k_exit_command;
    return k_exit_ok;
}

int handle_launch(const Options& options) {
    std::string studio_arg;
    std::uint16_t port = 0;
    int timeout_seconds = 30;
    bool reuse = false;
    bool discard_unsaved = false;
    std::vector<std::string> allowed_roots;
    std::string init_method;
    std::string init_path;

    for (std::size_t i = 1; i < options.args.size(); ++i) {
        const std::string& arg = options.args[i];
        if (arg == "--studio" && i + 1 < options.args.size()) {
            studio_arg = options.args[++i];
        } else if (arg == "--port" && i + 1 < options.args.size()) {
            try {
                const int parsed = std::stoi(options.args[++i]);
                if (parsed < 0 || parsed > 65535)
                    return emit_error(options, "INVALID_REQUEST", "--port must be in [0, 65535]", k_exit_usage);
                port = static_cast<std::uint16_t>(parsed);
            } catch (...) {
                return emit_error(options, "INVALID_REQUEST", "Invalid --port value", k_exit_usage);
            }
        } else if (arg == "--timeout" && i + 1 < options.args.size()) {
            try {
                timeout_seconds = std::stoi(options.args[++i]);
            } catch (...) {
                return emit_error(options, "INVALID_REQUEST", "Invalid --timeout value", k_exit_usage);
            }
            if (timeout_seconds < 1)
                return emit_error(options, "INVALID_REQUEST", "--timeout must be >= 1", k_exit_usage);
        } else if (arg == "--allow-root" && i + 1 < options.args.size()) {
            std::error_code ec;
            auto root = std::filesystem::absolute(options.args[++i], ec).lexically_normal();
            allowed_roots.push_back(ec ? options.args[i] : path_to_utf8(root));
        } else if (arg == "--reuse") {
            reuse = true;
        } else if (arg == "--discard-unsaved") {
            discard_unsaved = true;
        } else if ((arg == "--open" || arg == "--source" || arg == "--dataset") &&
                   i + 1 < options.args.size()) {
            if (!init_method.empty()) {
                return emit_error(
                    options, "INVALID_REQUEST",
                    "Specify at most one of --open, --source, or --dataset",
                    k_exit_usage);
            }
            init_method = arg == "--open" ? "studio.project.open"
                : arg == "--dataset" ? "studio.project.set_dataset"
                                     : "studio.project.set_source";
            init_path = options.args[++i];
        } else {
            return emit_error(
                options, "INVALID_REQUEST",
                "Unknown or incomplete option for launch: " + arg,
                k_exit_usage);
        }
    }

    Discovery ready{};
    bool reused = false;
    std::filesystem::path studio_exe;

    if (reuse) {
        Options probe_options = options;
        probe_options.pid = 0;
        std::string ignore_error;
        if (discover(probe_options, ready, ignore_error)) {
            reused = true;
        }
    }

    if (!reused) {
        studio_exe = resolve_studio_executable(studio_arg);
        if (studio_exe.empty()) {
            return emit_error(
                options, "NOT_FOUND",
                "Cannot locate photara_studio executable; pass --studio PATH or set PHOTARA_STUDIO",
                k_exit_connection);
        }
        SpawnedProcess spawned{};
        std::string spawn_error;
        if (!spawn_detached_studio(studio_exe, port, allowed_roots, spawned, spawn_error)) {
            return emit_error(
                options, "CONNECTION",
                "Failed to launch Photara Studio: " + spawn_error,
                k_exit_connection);
        }

        const auto deadline =
            std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
        bool found = false;
        while (std::chrono::steady_clock::now() <= deadline) {
            int exit_code = 0;
            if (spawned.exited(exit_code)) {
                return emit_error(
                    options, "CONNECTION",
                    "Photara Studio exited during startup with code " + std::to_string(exit_code),
                    k_exit_connection,
                    {{"pid", spawned.pid}, {"exit_code", exit_code}});
            }
            for (const Discovery& candidate : load_discoveries()) {
                if (candidate.pid != spawned.pid) continue;
                json health;
                if (probe_health(candidate, health, 2)) {
                    ready = candidate;
                    found = true;
                    break;
                }
            }
            if (found) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
        }
        if (!found) {
            return emit_error(
                options, "TIMEOUT",
                "Timed out waiting for Photara Studio control endpoint to become ready",
                k_exit_timeout,
                {{"pid", spawned.pid}, {"timeout_seconds", timeout_seconds}});
        }
    }

    json loaded = nullptr;
    if (!init_method.empty()) {
        json params{{"path", init_path}};
        if (discard_unsaved) params["discard_unsaved"] = true;
        std::string rpc_error;
        const json reply = rpc(ready, options, init_method, params, rpc_error);
        if (!ok(reply)) {
            if (options.json_output) print_json(reply, !options.json_lines);
            else print_failure(reply);
            return k_exit_command;
        }
        loaded = reply;
    }

    json payload{
        {"ok", true},
        {"pid", ready.pid},
        {"session_id", ready.session_id},
        {"url", ready.url},
        {"version", ready.version},
        {"reused", reused},
        {"allowed_roots", allowed_roots},
    };
    if (!studio_exe.empty()) payload["studio_path"] = path_to_utf8(studio_exe);
    if (!loaded.is_null()) payload["loaded"] = loaded;
    if (options.json_output) {
        print_json(payload, !options.json_lines);
    } else {
        std::cout << (reused ? "Reused" : "Launched")
                  << " Photara Studio PID " << ready.pid
                  << " (" << ready.url << ", session " << ready.session_id << ")\n";
    }
    return k_exit_ok;
}

#if defined(_WIN32)
struct WsaGuard {
    bool active{};
    WsaGuard() {
        WSADATA data{};
        active = WSAStartup(MAKEWORD(2, 2), &data) == 0;
    }
    ~WsaGuard() {
        if (active) WSACleanup();
    }
};
#endif

}  // namespace

int main(const int argc, char** argv) {
#if defined(_WIN32)
    SetConsoleOutputCP(CP_UTF8);
    WsaGuard wsa;
    if (!wsa.active) {
        std::cerr << "error: WSAStartup failed\n";
        return k_exit_connection;
    }
#endif
    const Options options = parse_options(argc, argv);
    if (!options.parse_error.empty()) {
        return emit_error(options, "INVALID_REQUEST", options.parse_error, k_exit_usage);
    }
    if (options.args.empty() || options.args[0] == "help" ||
        options.args[0] == "--help" || options.args[0] == "-h") {
        if (options.args.empty() && options.json_output) {
            return emit_error(
                options, "INVALID_REQUEST",
                "Missing command; run photara-ctl describe --json",
                k_exit_usage);
        }
        print_usage();
        return options.args.empty() ? k_exit_usage : k_exit_ok;
    }

    const std::string& command = options.args[0];
    if (command == "describe") {
        if (options.json_output) {
            print_json(describe_cli_json(), !options.json_lines);
        } else {
            print_usage();
        }
        return k_exit_ok;
    }
    if (command == "instances") {
        return handle_instances(options);
    }
    if (command == "launch") {
        return handle_launch(options);
    }

    const bool known_remote_command =
        command == "quit" || command == "doctor" || command == "state" ||
        command == "schema" || command == "params" || command == "job" ||
        command == "inspect" || command == "capture" || command == "window" ||
        command == "view" || command == "edit" || command == "quality" ||
        command == "export" || command == "project" || command == "events" ||
        command == "watch";
    if (!known_remote_command) {
        return emit_error(options, "INVALID_REQUEST", "Unknown command: " + command, k_exit_usage);
    }

    Discovery discovery;
    std::string discovery_error;
    if (!discover(options, discovery, discovery_error)) {
        return emit_error(options, "CONNECTION", discovery_error, k_exit_connection);
    }

    const auto call = [&](const std::string& method, const json& params) {
        std::string error;
        json result = rpc(discovery, options, method, params, error);
        if (!ok(result)) {
            if (options.json_output) print_json(result, !options.json_lines);
            else print_failure(result);
            std::exit(k_exit_command);
        }
        return result;
    };

    if (command == "quit") {
        bool force = false;
        bool wait_exit = true;
        int timeout_seconds = 15;
        for (std::size_t i = 1; i < options.args.size(); ++i) {
            const std::string& arg = options.args[i];
            if (arg == "--force") force = true;
            else if (arg == "--wait") wait_exit = true;
            else if (arg == "--no-wait") wait_exit = false;
            else if (arg == "--timeout" && i + 1 < options.args.size()) {
                try {
                    timeout_seconds = std::stoi(options.args[++i]);
                } catch (...) {
                    return emit_error(options, "INVALID_REQUEST", "Invalid --timeout value", k_exit_usage);
                }
                if (timeout_seconds < 1)
                    return emit_error(options, "INVALID_REQUEST", "--timeout must be >= 1", k_exit_usage);
            } else {
                return emit_error(options, "INVALID_REQUEST", "Unknown option for quit: " + arg, k_exit_usage);
            }
        }
        json result = call("studio.app.quit", json{{"force", force}});
        if (wait_exit) {
            const auto deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
            bool exited = false;
            while (std::chrono::steady_clock::now() <= deadline) {
                json health;
                const bool still_up = probe_health(discovery, health, 1);
                std::error_code ec;
                const bool file_present =
                    !discovery.file.empty() && std::filesystem::exists(discovery.file, ec);
                if (!still_up && !file_present) {
                    exited = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            result["exited"] = exited;
            if (!exited) {
                result["timed_out"] = true;
                if (options.json_output) print_json(result, !options.json_lines);
                else std::cerr << "error: Studio did not exit within timeout\n";
                return k_exit_timeout;
            }
        }
        if (options.json_output) print_json(result, !options.json_lines);
        else std::cout << "Photara Studio closed (PID " << result.value("pid", discovery.pid) << ")\n";
    } else if (command == "doctor") {
        const json ping = call("studio.ping", json::object());
        const json state = call("studio.get_state", json::object());
        if (options.json_output)
            print_json(json{{"ping", ping}, {"state", state}}, !options.json_lines);
        else {
            std::cout << "Connected to Photara Studio\n";
            print_state_human(state);
        }
    } else if (command == "state") {
        const json state = call("studio.get_state", json::object());
        if (options.json_output) print_json(state, !options.json_lines);
        else print_state_human(state);
    } else if (command == "schema") {
        const json schema = call("studio.params.describe", json::object());
        if (options.json_output) print_json(schema, !options.json_lines);
        else print_schema_human(schema);
    } else if (command == "params") {
        if (options.args.size() < 2) {
            return emit_error(options, "INVALID_REQUEST", "params requires get or set", k_exit_usage);
        }
        if (options.args[1] == "get") {
            const json state = call("studio.get_state", json::object());
            const json& settings = state["settings"];
            if (options.args.size() == 2) {
                print_json(settings, !options.json_lines);
            } else {
                json filtered = json::object();
                for (std::size_t i = 2; i < options.args.size(); ++i) {
                    const std::string& key = options.args[i];
                    if (!settings.contains(key)) {
                        return emit_error(
                            options, "INVALID_REQUEST",
                            "Unknown parameter: " + key,
                            k_exit_command, {{"key", key}});
                    }
                    filtered[key] = settings[key];
                }
                print_json(filtered, !options.json_lines);
            }
        } else if (options.args[1] == "set") {
            if (options.args.size() < 3) {
                return emit_error(options, "INVALID_REQUEST", "params set requires key=value arguments", k_exit_usage);
            }
            const json patch = [&] {
                json value = json::object();
                for (std::size_t i = 2; i < options.args.size(); ++i) {
                    const auto [key, parsed] = parse_assignment(options.args[i]);
                    value[key] = parsed;
                }
                return value;
            }();
            const json result = call(
                "studio.params.patch", json{{"patch", patch}});
            if (options.json_output) print_json(result, !options.json_lines);
            else {
                std::cout << "Updated:";
                for (const json& name : result["changed"])
                    std::cout << ' ' << name.get<std::string>();
                std::cout << '\n';
            }
        } else {
            return emit_error(options, "INVALID_REQUEST", "Unknown params subcommand: " + options.args[1], k_exit_usage);
        }
    } else if (command == "job") {
        if (options.args.size() < 2) {
            return emit_error(options, "INVALID_REQUEST", "job requires start, status, wait, pause, resume, or stop", k_exit_usage);
        }
        const std::string& action = options.args[1];
        if (action == "start") {
            if (options.args.size() < 3) {
                return emit_error(options, "INVALID_REQUEST", "job start requires a stage name", k_exit_usage);
            }
            json params{{"stage", options.args[2]}};
            bool wait_after = false;
            int timeout_seconds = 600;
            for (std::size_t i = 3; i < options.args.size(); ++i) {
                const std::string& flag = options.args[i];
                if (flag == "--dry-run") params["dry_run"] = true;
                else if (flag == "--wait") wait_after = true;
                else if (flag == "--timeout" && i + 1 < options.args.size()) {
                    try {
                        timeout_seconds = std::stoi(options.args[++i]);
                    } catch (...) {
                        return emit_error(options, "INVALID_REQUEST", "Invalid --timeout value", k_exit_usage);
                    }
                    if (timeout_seconds < 1)
                        return emit_error(options, "INVALID_REQUEST", "--timeout must be >= 1", k_exit_usage);
                } else {
                    return emit_error(options, "INVALID_REQUEST", "Unknown option for job start: " + flag, k_exit_usage);
                }
            }
            const json result = call("studio.job.start", params);
            if (wait_after && !params.value("dry_run", false) && !result.value("completed", false)) {
                json wait_params = json::object();
                if (result.contains("op_id") && result["op_id"].is_string())
                    wait_params["op_id"] = result["op_id"];
                json last;
                return wait_for_job_completion(discovery, options, wait_params, timeout_seconds, last);
            }
            if (options.json_output) print_json(result, !options.json_lines);
            else
                std::cout << "Started " << params["stage"]
                          << " op=" << result.value("op_id", "") << '\n';
        } else if (action == "status") {
            json params = json::object();
            if (options.args.size() == 4 && options.args[2] == "--op")
                params["op_id"] = options.args[3];
            else if (options.args.size() != 2)
                return emit_error(options, "INVALID_REQUEST", "Invalid arguments for job status", k_exit_usage);
            const json result = call("studio.job.status", params);
            if (options.json_output) print_json(result, !options.json_lines);
            else print_job_human(result["job"]);
        } else if (action == "wait") {
            int timeout_seconds = 60;
            json params = json::object();
            for (std::size_t i = 2; i < options.args.size(); ++i) {
                if (options.args[i] == "--timeout" && i + 1 < options.args.size()) {
                    try {
                        timeout_seconds = std::stoi(options.args[++i]);
                    } catch (...) {
                        return emit_error(options, "INVALID_REQUEST", "Invalid --timeout value", k_exit_usage);
                    }
                } else if (options.args[i] == "--op" && i + 1 < options.args.size())
                    params["op_id"] = options.args[++i];
                else
                    return emit_error(options, "INVALID_REQUEST", "Unknown option for job wait: " + options.args[i], k_exit_usage);
            }
            if (timeout_seconds < 1)
                return emit_error(options, "INVALID_REQUEST", "--timeout must be >= 1", k_exit_usage);
            json last;
            return wait_for_job_completion(discovery, options, params, timeout_seconds, last);
        } else if (action == "pause" || action == "resume" ||
                   action == "stop") {
            const json result = call(
                "studio.job.control", json{{"action", action}});
            if (options.json_output) print_json(result, !options.json_lines);
            else std::cout << "Job " << action << " requested\n";
        } else {
            return emit_error(options, "INVALID_REQUEST", "Unknown job action: " + action, k_exit_usage);
        }
    } else if (command == "inspect") {
        if (options.args.size() < 2 || options.args[1] != "logs") {
            return emit_error(options, "INVALID_REQUEST", "inspect supports only: logs", k_exit_usage);
        }
        int limit = 200;
        for (std::size_t i = 2; i < options.args.size(); ++i) {
            if (options.args[i] == "--limit" && i + 1 < options.args.size()) {
                try {
                    limit = std::stoi(options.args[++i]);
                } catch (...) {
                }
            }
        }
        const json result = call(
            "studio.inspect.logs", json{{"limit", limit}});
        if (options.json_output) {
            print_json(result, !options.json_lines);
        } else {
            for (const json& line : result["lines"])
                std::cout << line.value("time", "") << " ["
                          << line.value("severity", "") << "] "
                          << line.value("message", "") << '\n';
        }
    } else if (command == "capture") {
        std::string path;
        std::uint32_t max_long_edge = 0;
        bool overwrite = false;
        for (std::size_t i = 1; i < options.args.size(); ++i) {
            if (options.args[i] == "--out" && i + 1 < options.args.size())
                path = options.args[++i];
            else if (options.args[i] == "--overwrite")
                overwrite = true;
            else if (
                options.args[i] == "--max-long-edge" &&
                i + 1 < options.args.size()) {
                try {
                    max_long_edge = static_cast<std::uint32_t>(
                        std::stoul(options.args[++i]));
                } catch (...) {
                }
            }
        }
        if (path.empty()) {
            return emit_error(options, "INVALID_REQUEST", "capture requires --out PATH", k_exit_usage);
        }
        json params{{"path", path}, {"max_long_edge", max_long_edge}};
        if (overwrite) params["overwrite"] = true;
        const json result = call("studio.view.capture", params);
        if (options.json_output) print_json(result, !options.json_lines);
        else std::cout << "Captured " << result.value("path", "") << '\n';
    } else if (command == "window") {
        if (options.args.size() < 3 || options.args[1] != "open") {
            return emit_error(options, "INVALID_REQUEST", "window requires: open <video|mask>", k_exit_usage);
        }
        const json result = call(
            "studio.window.open", json{{"window", options.args[2]}});
        if (options.json_output) print_json(result, !options.json_lines);
        else
            std::cout << "Opened " << result.value("window", "")
                      << " window\n";
    } else if (command == "view") {
        if (options.args.size() < 3 || options.args[1] != "set")
            return emit_error(options, "INVALID_REQUEST", "view requires: set key=value...", k_exit_usage);
        json patch = json::object();
        for (std::size_t i = 2; i < options.args.size(); ++i) {
            const auto [name, value] = parse_assignment(options.args[i]);
            patch[name] = value;
        }
        const json result = call("studio.view.patch", {{"patch", patch}});
        print_json(result, options.json_output && !options.json_lines);
    } else if (command == "edit") {
        if (options.args.size() != 2)
            return emit_error(options, "INVALID_REQUEST", "edit requires an action name", k_exit_usage);
        const json result = call("studio.edit.apply", {{"action", options.args[1]}});
        print_json(result, options.json_output && !options.json_lines);
    } else if (command == "quality") {
        const json result = call("studio.inspect.quality", json::object());
        print_json(result, options.json_output && !options.json_lines);
    } else if (command == "export") {
        if (options.args.size() < 4 || (options.args[1] != "model" && options.args[1] != "mesh"))
            return emit_error(options, "INVALID_REQUEST", "export requires model or mesh with --out PATH", k_exit_usage);
        const bool is_mesh = options.args[1] == "mesh";
        json params = json::object();
        bool wait_export = false;
        int timeout_seconds = 600;
        for (std::size_t i = 2; i < options.args.size(); ++i) {
            const auto& flag = options.args[i];
            if (flag == "--overwrite") params["overwrite"] = true;
            else if (flag == "--include-texture") params["include_texture"] = true;
            else if (!is_mesh && flag == "--wait") wait_export = true;
            else if (!is_mesh && flag == "--timeout" && i + 1 < options.args.size()) {
                try {
                    timeout_seconds = std::stoi(options.args[++i]);
                } catch (...) {
                    return emit_error(options, "INVALID_REQUEST", "Invalid --timeout value", k_exit_usage);
                }
                if (timeout_seconds < 1)
                    return emit_error(options, "INVALID_REQUEST", "--timeout must be >= 1", k_exit_usage);
            } else if ((flag == "--out" || flag == "--format" || flag == "--sh-degree") &&
                       i + 1 < options.args.size()) {
                const std::string name = flag == "--out" ? "path" : flag == "--format" ? "format" : "sh_degree";
                const auto& value = options.args[++i];
                params[name] = flag == "--sh-degree" ? parse_value(value) : json(value);
            } else {
                return emit_error(options, "INVALID_REQUEST", "Unknown option for export: " + flag, k_exit_usage);
            }
        }
        json result = call(is_mesh ? "studio.export.mesh" : "studio.export.model", params);
        if (!is_mesh && wait_export && !result.value("completed", true)) {
            const auto begin = std::chrono::steady_clock::now();
            json export_state = json::object();
            bool timed_out = false;
            while (true) {
                const json status_reply = call("studio.job.status", json::object());
                export_state = status_reply["job"].value("splat_export", json::object());
                if (!export_state.value("running", false)) break;
                if (std::chrono::steady_clock::now() - begin >
                    std::chrono::seconds(std::max(1, timeout_seconds))) {
                    timed_out = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(500));
            }
            result["splat_export"] = export_state;
            if (timed_out) {
                result["timed_out"] = true;
                result["completed"] = false;
                print_json(result, options.json_output && !options.json_lines);
                return k_exit_timeout;
            }
            const std::string export_error = export_state.value("error", std::string{});
            if (!export_error.empty()) {
                return emit_error(
                    options, "INTERNAL", export_error, k_exit_command,
                    {{"path", result.value("path", "")}, {"splat_export", export_state}});
            }
            result["completed"] = true;
        }
        print_json(result, options.json_output && !options.json_lines);
    } else if (command == "project") {
        if (options.args.size() < 2) {
            return emit_error(options, "INVALID_REQUEST", "project requires open, set-source, set-dataset, or save", k_exit_usage);
        }
        const std::string& action = options.args[1];
        const std::string method =
            action == "open" ? "studio.project.open"
                : action == "save" ? "studio.project.save"
                : action == "set-dataset" ? "studio.project.set_dataset"
                                          : "studio.project.set_source";
        if (action != "open" && action != "set-source" && action != "set-dataset" &&
            action != "save") {
            return emit_error(options, "INVALID_REQUEST", "Unknown project action: " + action, k_exit_usage);
        }
        json params = json::object();
        for (std::size_t i = 2; i < options.args.size(); ++i) {
            if (action == "save" && options.args[i] == "--overwrite") params["overwrite"] = true;
            else if (action != "save" && options.args[i] == "--discard-unsaved") params["discard_unsaved"] = true;
            else if (!params.contains("path")) params["path"] = options.args[i];
            else return emit_error(options, "INVALID_REQUEST", "Unexpected argument for project: " + options.args[i], k_exit_usage);
        }
        if (action != "save" && !params.contains("path"))
            return emit_error(options, "INVALID_REQUEST", "project " + action + " requires a path", k_exit_usage);
        const json result = call(method, params);
        if (options.json_output) print_json(result, !options.json_lines);
        else std::cout << "Project updated: "
                       << result.value("message", "") << '\n';
    } else if (command == "events") {
        std::uint64_t since = 0;
        for (std::size_t i = 1; i < options.args.size(); ++i) {
            if (options.args[i] == "--since" && i + 1 < options.args.size()) {
                try {
                    since = std::stoull(options.args[++i]);
                } catch (...) {
                }
            }
        }
        std::string host;
        std::uint16_t port = 0;
        if (!parse_url(discovery.url, host, port)) {
            return emit_error(options, "CONNECTION", "Invalid discovery URL", k_exit_connection);
        }
        const HttpResponse response = http_request(
            host, port, "GET",
            "/v1/events?since=" + std::to_string(since),
            discovery.token, "");
        if (response.status != 200) {
            return emit_error(
                options, "CONNECTION", "HTTP " + std::to_string(response.status),
                k_exit_connection);
        }
        try {
            const json result = json::parse(response.body);
            print_json(result, !options.json_lines);
        } catch (const std::exception& error) {
            return emit_error(
                options, "INTERNAL",
                std::string("Invalid events response: ") + error.what(),
                k_exit_connection);
        }
    } else if (command == "watch") {
        std::string host;
        std::uint16_t port = 0;
        if (!parse_url(discovery.url, host, port)) {
            return emit_error(options, "CONNECTION", "Invalid discovery URL", k_exit_connection);
        }
        std::uint64_t since = 0;
        while (true) {
            const HttpResponse response = http_request(
                host, port, "GET",
                "/v1/events?since=" + std::to_string(since),
                discovery.token, "");
            if (response.status != 200) break;
            try {
                const json result = json::parse(response.body);
                for (const json& event : result["events"]) {
                    std::cout << event.dump() << std::endl;
                    since = std::max(since, event.value("id", std::uint64_t{0}));
                }
            } catch (...) {
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
    } else {
        return emit_error(options, "INVALID_REQUEST", "Unknown command: " + command, k_exit_usage);
    }

    return k_exit_ok;
}
