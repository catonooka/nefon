#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sys/socket.h>

#include <httplib.h>
#include <json.hpp>

#if defined(NEFON_HAS_CURL)
#include <curl/curl.h>
#endif

namespace hf {
namespace web_tools {

inline std::string to_lower_ascii(std::string_view s) {
    std::string out(s.size(), '\0');
    for (size_t i = 0; i < s.size(); ++i) {
        out[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return out;
}

inline std::string url_decode(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
        if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
        return -1;
    };
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '%' && i + 2 < s.size()) {
            int h1 = hex_val(s[i + 1]);
            int h2 = hex_val(s[i + 2]);
            if (h1 >= 0 && h2 >= 0) {
                out.push_back(static_cast<char>((h1 << 4) | h2));
                i += 2;
                continue;
            }
        } else if (s[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(s[i]);
    }
    return out;
}

inline std::string url_encode(std::string_view s) {
    static const char* kHex = "0123456789ABCDEF";
    std::string out;
    out.reserve(s.size() * 2);
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else if (c == ' ') {
            out.push_back('+');
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

struct ParsedUrl {
    std::string scheme; // "http" or "https"
    std::string host;   // lowercase, without IPv6 brackets
    bool is_ipv6_literal = false;
    int port = 80;
    std::string path_query; // starts with '/' or empty
};

inline bool is_public_ipv4(uint32_t ip_host_order) {
    const uint32_t a = (ip_host_order >> 24) & 0xFFu;
    const uint32_t b = (ip_host_order >> 16) & 0xFFu;
    const uint32_t c = (ip_host_order >> 8) & 0xFFu;
    if (a == 0) return false;                           // 0.0.0.0/8 (this network)
    if (a == 10) return false;                          // 10.0.0.0/8 (RFC1918)
    if (a == 100 && b >= 64 && b <= 127) return false;  // 100.64.0.0/10 (CGNAT)
    if (a == 127) return false;                         // 127.0.0.0/8 (loopback)
    if (a == 169 && b == 254) return false;             // 169.254.0.0/16 (link-local / cloud metadata)
    if (a == 172 && b >= 16 && b <= 31) return false;   // 172.16.0.0/12 (RFC1918)
    if (a == 192 && b == 0 && c == 0) return false;     // 192.0.0.0/24 (IETF protocol assignments)
    if (a == 192 && b == 0 && c == 2) return false;     // 192.0.2.0/24 (TEST-NET-1)
    if (a == 192 && b == 168) return false;             // 192.168.0.0/16 (RFC1918)
    if (a == 198 && (b == 18 || b == 19)) return false; // 198.18.0.0/15 (benchmarking)
    if (a >= 224) return false;                         // 224.0.0.0/4 multicast + 240.0.0.0/4 reserved/broadcast
    return true;
}

inline bool is_public_ipv6(const struct in6_addr& addr) {
    const uint8_t* b = addr.s6_addr;
    // Unspecified (::) and loopback (::1)
    bool all_zero_15 = true;
    for (int i = 0; i < 15; ++i) {
        if (b[i] != 0) { all_zero_15 = false; break; }
    }
    if (all_zero_15 && (b[15] == 0 || b[15] == 1)) return false;

    // IPv4-mapped IPv6 (::ffff:0:0/96)
    bool is_v4_mapped = true;
    for (int i = 0; i < 10; ++i) {
        if (b[i] != 0) { is_v4_mapped = false; break; }
    }
    if (is_v4_mapped && b[10] == 0xFF && b[11] == 0xFF) {
        uint32_t v4 = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
                      (uint32_t(b[14]) << 8)  | uint32_t(b[15]);
        return is_public_ipv4(v4);
    }

    // Well-known NAT64 prefix (64:ff9b::/96)
    if (b[0] == 0x00 && b[1] == 0x64 && b[2] == 0xFF && b[3] == 0x9B) {
        bool zero_mid = true;
        for (int i = 4; i < 12; ++i) {
            if (b[i] != 0) { zero_mid = false; break; }
        }
        if (zero_mid) {
            uint32_t v4 = (uint32_t(b[12]) << 24) | (uint32_t(b[13]) << 16) |
                          (uint32_t(b[14]) << 8)  | uint32_t(b[15]);
            return is_public_ipv4(v4);
        }
    }

    // Link-local fe80::/10 (top 10 bits == 1111 1110 10 -> b[0]==0xFE, (b[1]&0xC0)==0x80)
    if (b[0] == 0xFE && (b[1] & 0xC0) == 0x80) return false;
    // Site-local deprecated fec0::/10
    if (b[0] == 0xFE && (b[1] & 0xC0) == 0xC0) return false;
    // Unique local fc00::/7
    if ((b[0] & 0xFE) == 0xFC) return false;
    // Multicast ff00::/8
    if (b[0] == 0xFF) return false;
    // Documentation 2001:db8::/32
    if (b[0] == 0x20 && b[1] == 0x01 && b[2] == 0x0D && b[3] == 0xB8) return false;

    return true;
}

inline bool parse_http_url(std::string_view url, ParsedUrl& out, std::string* reason = nullptr) {
    auto fail = [&](const char* msg) {
        if (reason) *reason = msg;
        return false;
    };
    if (url.empty() || url.size() > 4096) return fail("URL is empty or too long");
    for (unsigned char c : url) {
        if (c <= 0x1F || c == 0x7F || std::isspace(c)) return fail("URL contains whitespace or control characters");
    }
    size_t scheme_end = url.find("://");
    if (scheme_end == std::string_view::npos) return fail("Missing URL scheme (must start with http:// or https://)");
    out.scheme = to_lower_ascii(url.substr(0, scheme_end));
    if (out.scheme != "http" && out.scheme != "https") return fail("Only http:// and https:// URLs are allowed");

    std::string_view rest = url.substr(scheme_end + 3);
    size_t auth_end = rest.find_first_of("/?#");
    std::string_view authority = (auth_end == std::string_view::npos) ? rest : rest.substr(0, auth_end);
    out.path_query = (auth_end == std::string_view::npos) ? "/" : std::string(rest.substr(auth_end));
    if (authority.empty()) return fail("Missing host in URL");
    if (authority.find('@') != std::string_view::npos) return fail("Credentials in URL are not allowed");

    out.port = (out.scheme == "https") ? 443 : 80;
    out.is_ipv6_literal = false;
    std::string_view port_str;
    if (authority.front() == '[') {
        size_t rb = authority.find(']');
        if (rb == std::string_view::npos) return fail("Malformed IPv6 host");
        out.host = to_lower_ascii(authority.substr(1, rb - 1));
        out.is_ipv6_literal = true;
        if (rb + 1 < authority.size()) {
            if (authority[rb + 1] != ':') return fail("Malformed authority after IPv6 host");
            port_str = authority.substr(rb + 2);
        }
    } else {
        size_t colon = authority.rfind(':');
        if (colon != std::string_view::npos) {
            out.host = to_lower_ascii(authority.substr(0, colon));
            port_str = authority.substr(colon + 1);
        } else {
            out.host = to_lower_ascii(authority);
        }
    }
    if (out.host.empty()) return fail("Empty host");
    if (out.host.back() == '.') return fail("Trailing dot in hostname is not allowed");
    if (!port_str.empty()) {
        int p = 0;
        for (char ch : port_str) {
            if (!std::isdigit(static_cast<unsigned char>(ch))) return fail("Invalid port in URL");
            p = p * 10 + (ch - '0');
            if (p > 65535) return fail("Port out of range");
        }
        if (p <= 0) return fail("Port must be > 0");
        out.port = p;
    }
    return true;
}

// Offline syntactic + literal IP SSRF guard. Catches non-HTTP schemes, embedded credentials,
// local domain names, canonical and alternate IPv4 encodings (decimal/hex/octal/shortened like
// 2130706433, 0x7f000001, 127.1), and IPv6 literals (including ::ffff:127.0.0.1, 0::1, fe90::1).
inline bool is_safe_public_http_url(std::string_view url, std::string* reason = nullptr) {
    auto fail = [&](const char* msg) {
        if (reason) *reason = msg;
        return false;
    };
    ParsedUrl p;
    if (!parse_http_url(url, p, reason)) return false;

    const std::string& host = p.host;
    if (host == "localhost" || host == "localhost.localdomain" ||
        host.ends_with(".localhost") || host.ends_with(".local") ||
        host.ends_with(".internal")) {
        return fail("Access to loopback or local network hosts is blocked");
    }

    // Check IPv6 literal (handles non-canonical 0::1, ::ffff:127.0.0.1, fe90::1, etc.)
    struct in6_addr addr6{};
    if (inet_pton(AF_INET6, host.c_str(), &addr6) == 1) {
        if (!is_public_ipv6(addr6)) {
            return fail("Access to private, loopback, or link-local IPv6 addresses is blocked");
        }
        return true;
    }
    if (p.is_ipv6_literal) {
        return fail("Invalid IPv6 literal host");
    }

    // Check canonical IPv4 and BSD alternate IPv4 encodings (2130706433, 0x7f000001, 127.1, 0177.0.0.1)
    struct in_addr addr4{};
    if (inet_aton(host.c_str(), &addr4) != 0) {
        if (!is_public_ipv4(ntohl(addr4.s_addr))) {
            return fail("Access to private, loopback, or link-local IP addresses is blocked");
        }
        return true;
    }
    return true;
}

// Resolve `host` via getaddrinfo(), verify EVERY returned IPv4/IPv6 address is public,
// and output the first validated IP string for CURLOPT_RESOLVE pinning (anti-DNS-rebinding).
inline bool resolve_and_validate_host(const ParsedUrl& p, std::string& out_pinned_ip, std::string* reason = nullptr) {
    auto fail = [&](const char* msg) {
        if (reason) *reason = msg;
        return false;
    };
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    const std::string port_s = std::to_string(p.port);
    struct addrinfo* res = nullptr;
    int gai = getaddrinfo(p.host.c_str(), port_s.c_str(), &hints, &res);
    if (gai != 0 || !res) {
        if (reason) *reason = std::string("DNS resolution failed: ") + gai_strerror(gai);
        return false;
    }

    bool found_any = false;
    std::string first_ip;
    for (struct addrinfo* ai = res; ai != nullptr; ai = ai->ai_next) {
        char ipbuf[INET6_ADDRSTRLEN] = {};
        if (ai->ai_family == AF_INET) {
            auto* sin = reinterpret_cast<struct sockaddr_in*>(ai->ai_addr);
            if (!is_public_ipv4(ntohl(sin->sin_addr.s_addr))) {
                freeaddrinfo(res);
                return fail("Resolved IPv4 address is private, loopback, or link-local");
            }
            if (!found_any && inet_ntop(AF_INET, &sin->sin_addr, ipbuf, sizeof(ipbuf))) {
                first_ip = ipbuf;
                found_any = true;
            }
        } else if (ai->ai_family == AF_INET6) {
            auto* sin6 = reinterpret_cast<struct sockaddr_in6*>(ai->ai_addr);
            if (!is_public_ipv6(sin6->sin6_addr)) {
                freeaddrinfo(res);
                return fail("Resolved IPv6 address is private, loopback, or link-local");
            }
            if (!found_any && inet_ntop(AF_INET6, &sin6->sin6_addr, ipbuf, sizeof(ipbuf))) {
                first_ip = ipbuf;
                found_any = true;
            }
        }
    }
    freeaddrinfo(res);
    if (!found_any) {
        return fail("Host resolved to no usable IP addresses");
    }
    out_pinned_ip = first_ip;
    return true;
}

// Resolve a redirect Location header (absolute, protocol-relative, or path-relative) against `base`.
inline std::string resolve_redirect_url(const ParsedUrl& base, std::string_view location) {
    while (!location.empty() && std::isspace(static_cast<unsigned char>(location.front()))) location.remove_prefix(1);
    while (!location.empty() && std::isspace(static_cast<unsigned char>(location.back()))) location.remove_suffix(1);
    if (location.empty()) return {};
    if (location.find("://") != std::string_view::npos) {
        return std::string(location);
    }
    if (location.starts_with("//")) {
        return base.scheme + ":" + std::string(location);
    }
    std::string origin = base.scheme + "://" + (base.is_ipv6_literal ? ("[" + base.host + "]") : base.host);
    const int def_port = (base.scheme == "https") ? 443 : 80;
    if (base.port != def_port) origin += ":" + std::to_string(base.port);
    if (location.front() == '/') {
        return origin + std::string(location);
    }
    // Relative path against base directory
    std::string_view bp = base.path_query;
    size_t q = bp.find_first_of("?#");
    if (q != std::string_view::npos) bp = bp.substr(0, q);
    size_t slash = bp.rfind('/');
    std::string dir = (slash == std::string_view::npos) ? "/" : std::string(bp.substr(0, slash + 1));
    return origin + dir + std::string(location);
}

inline std::string decode_html_entities(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] != '&') {
            out.push_back(s[i]);
            continue;
        }
        size_t semi = s.find(';', i + 1);
        if (semi == std::string_view::npos || semi - i > 10) {
            out.push_back('&');
            continue;
        }
        std::string_view ent = s.substr(i + 1, semi - i - 1);
        if (ent == "amp") out.push_back('&');
        else if (ent == "lt") out.push_back('<');
        else if (ent == "gt") out.push_back('>');
        else if (ent == "quot") out.push_back('"');
        else if (ent == "apos" || ent == "#39" || ent == "#x27") out.push_back('\'');
        else if (ent == "nbsp") out.push_back(' ');
        else if (ent.size() >= 2 && ent[0] == '#') {
            unsigned long cp = 0;
            try {
                cp = (ent[1] == 'x' || ent[1] == 'X')
                    ? std::stoul(std::string(ent.substr(2)), nullptr, 16)
                    : std::stoul(std::string(ent.substr(1)), nullptr, 10);
            } catch (...) {
                cp = 0;
            }
            if (cp >= 32 && cp < 127) {
                out.push_back(static_cast<char>(cp));
            } else if (cp == 10 || cp == 13 || cp == 9) {
                out.push_back(' ');
            } else {
                out.append(s.substr(i, semi - i + 1));
            }
        } else {
            out.append(s.substr(i, semi - i + 1));
        }
        i = semi;
    }
    return out;
}

// Extract inner HTML of the first non-empty <tag ...>...</tag> block (handles nesting).
inline std::string_view extract_tag_inner(std::string_view html, const std::string& lower, std::string_view tag_name) {
    const std::string open_pat = "<" + std::string(tag_name);
    const std::string close_pat = "</" + std::string(tag_name);
    size_t pos = 0;
    while (pos < lower.size()) {
        size_t start = lower.find(open_pat, pos);
        if (start == std::string::npos) return {};
        size_t after_name = start + open_pat.size();
        if (after_name < lower.size() &&
            !std::isspace(static_cast<unsigned char>(lower[after_name])) &&
            lower[after_name] != '>' && lower[after_name] != '/') {
            pos = after_name;
            continue;
        }
        size_t gt = lower.find('>', after_name);
        if (gt == std::string::npos) return {};
        if (gt > start && lower[gt - 1] == '/') {
            pos = gt + 1;
            continue;
        }
        int depth = 1;
        size_t scan = gt + 1;
        while (scan < lower.size() && depth > 0) {
            size_t next_open = lower.find(open_pat, scan);
            size_t next_close = lower.find(close_pat, scan);
            if (next_close == std::string::npos) return html.substr(gt + 1);
            if (next_open != std::string::npos && next_open < next_close) {
                size_t an = next_open + open_pat.size();
                if (an < lower.size() && (std::isspace(static_cast<unsigned char>(lower[an])) || lower[an] == '>')) {
                    ++depth;
                }
                scan = an;
            } else {
                size_t cn = next_close + close_pat.size();
                if (cn < lower.size() && (std::isspace(static_cast<unsigned char>(lower[cn])) || lower[cn] == '>')) {
                    --depth;
                    if (depth == 0) {
                        return html.substr(gt + 1, next_close - (gt + 1));
                    }
                }
                scan = cn;
            }
        }
        return {};
    }
    return {};
}

// Convert HTML (or plain text) into compact readable text with script/style/nav boilerplate stripped.
inline std::string html_to_readable_text(std::string_view html, size_t max_chars = 12000) {
    auto render_fragment = [](std::string_view frag, size_t limit) -> std::string {
        std::string lower = to_lower_ascii(frag);
        std::string raw;
        raw.reserve(std::min(frag.size(), limit * 2 + 1024));

        auto is_block_tag = [](std::string_view tag) -> bool {
            return tag == "p" || tag == "/p" || tag == "div" || tag == "/div" ||
                   tag == "br" || tag == "br/" || tag == "li" || tag == "/li" ||
                   tag == "tr" || tag == "/tr" || tag == "section" || tag == "/section" ||
                   tag == "article" || tag == "/article" || tag == "pre" || tag == "/pre" ||
                   (tag.size() == 2 && tag[0] == 'h' && tag[1] >= '1' && tag[1] <= '6') ||
                   (tag.size() == 3 && tag[0] == '/' && tag[1] == 'h' && tag[2] >= '1' && tag[2] <= '6');
        };
        auto is_skip_tag = [](std::string_view tag) -> bool {
            return tag == "script" || tag == "style" || tag == "noscript" ||
                   tag == "svg" || tag == "template" || tag == "iframe" ||
                   tag == "nav" || tag == "footer" || tag == "head";
        };

        size_t i = 0;
        const size_t n = frag.size();
        while (i < n) {
            if (frag[i] == '<') {
                if (lower.compare(i, 4, "<!--") == 0) {
                    size_t end = lower.find("-->", i + 4);
                    i = (end == std::string::npos) ? n : (end + 3);
                    continue;
                }
                size_t gt = frag.find('>', i + 1);
                if (gt == std::string_view::npos) break;
                size_t ts = i + 1;
                while (ts < gt && std::isspace(static_cast<unsigned char>(frag[ts]))) ++ts;
                size_t te = ts;
                while (te < gt && !std::isspace(static_cast<unsigned char>(frag[te])) && frag[te] != '/') ++te;
                if (te < gt && frag[ts] == '/' && te == ts) {
                    ++te;
                    while (te < gt && !std::isspace(static_cast<unsigned char>(frag[te]))) ++te;
                }
                std::string tag = lower.substr(ts, te - ts);
                if (is_skip_tag(tag)) {
                    std::string close_tag = "</" + tag;
                    size_t close_pos = lower.find(close_tag, gt + 1);
                    if (close_pos == std::string::npos) {
                        i = gt + 1;
                        continue;
                    }
                    size_t close_gt = lower.find('>', close_pos + close_tag.size());
                    i = (close_gt == std::string::npos) ? n : (close_gt + 1);
                    continue;
                }
                if (is_block_tag(tag)) {
                    raw.push_back('\n');
                } else {
                    raw.push_back(' ');
                }
                i = gt + 1;
            } else {
                raw.push_back(frag[i]);
                ++i;
            }
        }

        std::string decoded = decode_html_entities(raw);
        std::string clean;
        clean.reserve(std::min(decoded.size(), limit + 64));
        bool last_space = true;
        int newline_run = 0;
        for (char c : decoded) {
            if (c == '\r') continue;
            if (c == '\n') {
                if (newline_run < 2 && !clean.empty()) {
                    clean.push_back('\n');
                    ++newline_run;
                }
                last_space = true;
            } else if (std::isspace(static_cast<unsigned char>(c))) {
                if (!last_space) {
                    clean.push_back(' ');
                    last_space = true;
                }
            } else {
                clean.push_back(c);
                last_space = false;
                newline_run = 0;
            }
            if (clean.size() >= limit) break;
        }
        while (!clean.empty() && std::isspace(static_cast<unsigned char>(clean.back()))) {
            clean.pop_back();
        }
        if (clean.size() >= limit) {
            clean += "\n... [truncated]";
        }
        return clean;
    };

    std::string lower_full = to_lower_ascii(html);
    std::string title;
    if (auto t_inner = extract_tag_inner(html, lower_full, "title"); !t_inner.empty()) {
        title = render_fragment(t_inner, 256);
    }

    for (std::string_view landmark : {"main", "article"}) {
        auto inner = extract_tag_inner(html, lower_full, landmark);
        if (inner.size() >= 120) {
            std::string body_txt = render_fragment(inner, max_chars);
            if (body_txt.size() >= 80) {
                if (!title.empty() && body_txt.find(title) == std::string::npos) {
                    return "Title: " + title + "\n\n" + body_txt;
                }
                return body_txt;
            }
        }
    }

    std::string full_txt = render_fragment(html, max_chars);
    if (!title.empty() && full_txt.find(title) == std::string::npos && full_txt.size() + title.size() + 10 <= max_chars + 64) {
        return "Title: " + title + "\n\n" + full_txt;
    }
    return full_txt;
}

// Parse DuckDuckGo HTML lite search results into structured JSON array.
inline nlohmann::json parse_ddg_html_results(std::string_view html, int max_results = 5) {
    nlohmann::json results = nlohmann::json::array();
    if (max_results < 1) max_results = 1;
    if (max_results > 10) max_results = 10;

    size_t pos = 0;
    while (pos < html.size() && static_cast<int>(results.size()) < max_results) {
        size_t a_cls = html.find("class=\"result__a\"", pos);
        if (a_cls == std::string_view::npos) break;
        size_t tag_start = html.rfind('<', a_cls);
        size_t tag_end = html.find('>', a_cls);
        if (tag_start == std::string_view::npos || tag_end == std::string_view::npos) break;

        std::string_view a_tag = html.substr(tag_start, tag_end - tag_start + 1);
        std::string href;
        size_t hp = a_tag.find("href=\"");
        if (hp != std::string_view::npos) {
            size_t he = a_tag.find('"', hp + 6);
            if (he != std::string_view::npos) {
                href = decode_html_entities(a_tag.substr(hp + 6, he - (hp + 6)));
            }
        }
        size_t uddg = href.find("uddg=");
        if (uddg != std::string::npos) {
            size_t amp = href.find('&', uddg + 5);
            std::string enc = (amp == std::string::npos) ? href.substr(uddg + 5) : href.substr(uddg + 5, amp - (uddg + 5));
            href = url_decode(enc);
        } else if (href.starts_with("//")) {
            href = "https:" + href;
        }

        size_t a_close = html.find("</a>", tag_end + 1);
        if (a_close == std::string_view::npos) break;
        std::string title = html_to_readable_text(html.substr(tag_end + 1, a_close - (tag_end + 1)), 300);

        size_t next_a = html.find("class=\"result__a\"", a_close + 4);
        size_t snip_cls = html.find("class=\"result__snippet\"", a_close + 4);
        std::string snippet;
        if (snip_cls != std::string_view::npos && (next_a == std::string_view::npos || snip_cls < next_a)) {
            size_t s_gt = html.find('>', snip_cls);
            if (s_gt != std::string_view::npos) {
                size_t s_end = html.find("</a>", s_gt + 1);
                size_t s_end_div = html.find("</div>", s_gt + 1);
                size_t close_s = std::min(s_end, s_end_div);
                if (close_s != std::string_view::npos && close_s > s_gt) {
                    snippet = html_to_readable_text(html.substr(s_gt + 1, close_s - (s_gt + 1)), 500);
                }
            }
        }

        if (!title.empty() && !href.empty()) {
            results.push_back({
                {"title", title},
                {"url", href},
                {"snippet", snippet}
            });
        }
        pos = a_close + 4;
    }
    return results;
}

struct HttpFetchResult {
    bool ok = false;
    long status_code = 0;
    std::string content_type;
    std::string final_url;
    std::string body;
    std::string error;
};

#if defined(NEFON_HAS_CURL)
inline void ensure_curl_global_init() {
    static std::once_flag once;
    std::call_once(once, []() {
        curl_global_init(CURL_GLOBAL_DEFAULT);
    });
}
#endif

// SSRF-hardened HTTP(S) GET: validates each redirect hop before connecting, resolves DNS
// via getaddrinfo() and verifies every returned IP is public, and pins the validated IP
// via CURLOPT_RESOLVE to prevent DNS rebinding.
inline HttpFetchResult http_get_url(const std::string& url, size_t max_bytes = (2u << 20)) {
    HttpFetchResult out;
#if defined(NEFON_HAS_CURL)
    ensure_curl_global_init();

    struct CurlWriteCtx {
        std::string* dst;
        size_t limit;
    };
    auto write_cb = [](char* ptr, size_t size, size_t nmemb, void* userdata) -> size_t {
        auto* ctx = static_cast<CurlWriteCtx*>(userdata);
        const size_t total = size * nmemb;
        if (ctx->dst->size() >= ctx->limit) return 0;
        const size_t take = std::min(total, ctx->limit - ctx->dst->size());
        ctx->dst->append(ptr, take);
        return total;
    };
    auto header_cb = [](char* buffer, size_t size, size_t nitems, void* userdata) -> size_t {
        const size_t total = size * nitems;
        auto* loc = static_cast<std::string*>(userdata);
        std::string_view line(buffer, total);
        if (line.size() >= 9 && to_lower_ascii(line.substr(0, 9)) == "location:") {
            std::string_view val = line.substr(9);
            while (!val.empty() && (val.front() == ' ' || val.front() == '\t')) val.remove_prefix(1);
            while (!val.empty() && (val.back() == '\r' || val.back() == '\n' || val.back() == ' ')) val.remove_suffix(1);
            *loc = std::string(val);
        }
        return total;
    };

    constexpr int kMaxRedirects = 5;
    std::string cur_url = url;
    for (int hop = 0; hop <= kMaxRedirects; ++hop) {
        std::string reason;
        if (!is_safe_public_http_url(cur_url, &reason)) {
            out.error = (hop > 0 ? "Redirect blocked: " : "") + reason;
            return out;
        }
        ParsedUrl parsed;
        if (!parse_http_url(cur_url, parsed, &reason)) {
            out.error = reason;
            return out;
        }
        std::string pinned_ip;
        if (!resolve_and_validate_host(parsed, pinned_ip, &reason)) {
            out.error = (hop > 0 ? "Redirect blocked: " : "") + reason;
            return out;
        }

        CURL* curl = curl_easy_init();
        if (!curl) {
            out.error = "Failed to initialize libcurl";
            return out;
        }

        out.body.clear();
        out.content_type.clear();
        out.status_code = 0;
        std::string location;
        CurlWriteCtx wctx{&out.body, max_bytes};

        struct curl_slist* resolve_list = nullptr;
        if (!parsed.is_ipv6_literal) {
            std::string ip_fmt = (pinned_ip.find(':') != std::string::npos) ? ("[" + pinned_ip + "]") : pinned_ip;
            std::string resolve_entry = parsed.host + ":" + std::to_string(parsed.port) + ":" + ip_fmt;
            resolve_list = curl_slist_append(resolve_list, resolve_entry.c_str());
            if (resolve_list) {
                curl_easy_setopt(curl, CURLOPT_RESOLVE, resolve_list);
            }
        }

        curl_easy_setopt(curl, CURLOPT_URL, cur_url.c_str());
        curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 0L); // manual hop-by-hop validation
        curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT, 8L);
        curl_easy_setopt(curl, CURLOPT_TIMEOUT, 15L);
        curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
        curl_easy_setopt(curl, CURLOPT_USERAGENT, "Nefon-WebFetch/1.0 (+https://github.com/catonooka/nefon)");
        curl_easy_setopt(curl, CURLOPT_ACCEPT_ENCODING, "");
#if defined(LIBCURL_VERSION_NUM) && (LIBCURL_VERSION_NUM >= 0x075500)
        curl_easy_setopt(curl, CURLOPT_PROTOCOLS_STR, "http,https");
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
#else
        curl_easy_setopt(curl, CURLOPT_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
        curl_easy_setopt(curl, CURLOPT_REDIR_PROTOCOLS, CURLPROTO_HTTP | CURLPROTO_HTTPS);
#endif
        curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, +write_cb);
        curl_easy_setopt(curl, CURLOPT_WRITEDATA, &wctx);
        curl_easy_setopt(curl, CURLOPT_HEADERFUNCTION, +header_cb);
        curl_easy_setopt(curl, CURLOPT_HEADERDATA, &location);

        CURLcode rc = curl_easy_perform(curl);
        curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &out.status_code);
        char* ct = nullptr;
        if (curl_easy_getinfo(curl, CURLINFO_CONTENT_TYPE, &ct) == CURLE_OK && ct) {
            out.content_type = ct;
        }
        curl_easy_cleanup(curl);
        if (resolve_list) curl_slist_free_all(resolve_list);

        if (rc != CURLE_OK && !(rc == CURLE_WRITE_ERROR && out.body.size() >= max_bytes)) {
            out.error = curl_easy_strerror(rc);
            return out;
        }

        const bool is_redirect = (out.status_code == 301 || out.status_code == 302 ||
                                  out.status_code == 303 || out.status_code == 307 ||
                                  out.status_code == 308);
        if (is_redirect && !location.empty()) {
            if (hop == kMaxRedirects) {
                out.error = "Too many redirects";
                return out;
            }
            cur_url = resolve_redirect_url(parsed, location);
            continue;
        }

        out.final_url = cur_url;
        out.ok = (out.status_code >= 200 && out.status_code < 400);
        if (!out.ok && out.error.empty()) {
            out.error = "HTTP status " + std::to_string(out.status_code);
        }
        return out;
    }
    out.error = "Too many redirects";
    return out;
#else
    std::string reason;
    if (!is_safe_public_http_url(url, &reason)) {
        out.error = reason;
        return out;
    }
    (void)max_bytes;
    out.error = "Server was built without libcurl support";
    return out;
#endif
}

// Mount POST /api/tools/web_fetch and POST /api/tools/web_search on the given server.
inline void register_web_tool_routes(httplib::Server& svr, bool web_fetch_enabled = false, bool web_search_enabled = false) {
#if defined(NEFON_HAS_CURL)
    if (web_fetch_enabled || web_search_enabled) {
        ensure_curl_global_init();
    }
#endif
    svr.Post("/api/tools/web_fetch", [web_fetch_enabled](const httplib::Request& req, httplib::Response& res) {
        if (!web_fetch_enabled) {
            res.status = 403;
            res.set_content(nlohmann::json({
                {"ok", false},
                {"error", "web_fetch is disabled by server configuration (enable with --web-tools)"}
            }).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }
        const std::string url = body.value("url", "");
        size_t max_chars = 12000;
        if (body.contains("max_chars") && body["max_chars"].is_number_integer()) {
            int mc = body["max_chars"].get<int>();
            max_chars = static_cast<size_t>(std::clamp(mc, 500, 32000));
        }

        auto fetched = http_get_url(url);
        if (!fetched.ok) {
            res.set_content(nlohmann::json({
                {"ok", false},
                {"url", url},
                {"status", fetched.status_code},
                {"error", fetched.error}
            }).dump(), "application/json");
            return;
        }

        const std::string ct_low = to_lower_ascii(fetched.content_type);
        std::string text;
        if (ct_low.find("html") != std::string::npos || ct_low.find("xml") != std::string::npos) {
            text = html_to_readable_text(fetched.body, max_chars);
        } else {
            text = fetched.body.size() > max_chars
                ? (fetched.body.substr(0, max_chars) + "\n... [truncated]")
                : fetched.body;
        }

        res.set_content(nlohmann::json({
            {"ok", true},
            {"url", fetched.final_url},
            {"status", fetched.status_code},
            {"content_type", fetched.content_type},
            {"content", text}
        }).dump(), "application/json");
    });

    svr.Post("/api/tools/web_search", [web_search_enabled](const httplib::Request& req, httplib::Response& res) {
        if (!web_search_enabled) {
            res.status = 403;
            res.set_content(nlohmann::json({
                {"ok", false},
                {"error", "web_search is disabled by server configuration (enable with --web-tools or --web-search)"}
            }).dump(), "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body);
        } catch (...) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Invalid JSON"}}).dump(), "application/json");
            return;
        }
        const std::string query = body.value("query", "");
        if (query.empty() || query.size() > 512) {
            res.status = 400;
            res.set_content(nlohmann::json({{"ok", false}, {"error", "Query must be 1..512 characters"}}).dump(), "application/json");
            return;
        }
        int max_results = 5;
        if (body.contains("max_results") && body["max_results"].is_number_integer()) {
            max_results = std::clamp(body["max_results"].get<int>(), 1, 10);
        }
        const std::string ddg_url = "https://html.duckduckgo.com/html/?q=" + url_encode(query);
        auto fetched = http_get_url(ddg_url, 512u << 10);
        if (!fetched.ok) {
            res.set_content(nlohmann::json({
                {"ok", false},
                {"query", query},
                {"error", fetched.error}
            }).dump(), "application/json");
            return;
        }
        auto results = parse_ddg_html_results(fetched.body, max_results);
        res.set_content(nlohmann::json({
            {"ok", true},
            {"query", query},
            {"results", results}
        }).dump(), "application/json");
    });
}

} // namespace web_tools
} // namespace hf
