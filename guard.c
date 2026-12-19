/*
 * guard.c — Sentinel's live attack guard for Linux (included by main.c).
 *
 *   ./sentinel --guard                    look for attacks in progress (read-only)
 *   ./sentinel --guard --apply [--yes]    also stop them: block attacker IPs, kill
 *                                         malicious processes, disable bad cron lines
 *   ./sentinel --guard --watch 30         re-check every 30 s, report what is new
 *
 * Checks: SSH brute force (and a successful login after one), reverse shells,
 * crypto-miners, programs running from /tmp, /dev/shm or memory only,
 * connections to typical C2 / mining ports, malicious cron entries,
 * /etc/ld.so.preload hooks, extra UID-0 accounts and freshly changed
 * authorized_keys. Each finding names its MITRE ATT&CK technique.
 *
 * Safety: nothing changes without --apply. Loopback and private addresses and
 * the address you are logged in from are never blocked; PID 1, Sentinel and
 * its parent are never killed; files are moved to quarantine, not deleted, and
 * cron files are backed up before a line is commented out.
 * Test overrides: SLM_AUTHLOG (log file), SLM_GUARD_CRON (colon-separated files), SLM_GUARD_CHECKS
 * (subset of ssh,procs,net,persist),
 * SLM_QUARANTINE (quarantine dir, default /var/lib/sentinel/quarantine).
 */
#include <signal.h>

enum { ACT_NONE, ACT_BLOCK, ACT_KILL, ACT_CRON };
typedef struct {
    int sev;                     /* 2 critical, 1 warning, 0 info */
    char id[16], title[64], detail[400];
    int act; char ip[64]; int pid; char file[300]; char line[400];
} Finding;
#define MAX_FIND 64
static Finding g_find[MAX_FIND]; static int g_nfind;

static Finding *gf_add(int sev, const char *id, const char *title) {
    if (g_nfind >= MAX_FIND) return NULL;
    Finding *f = &g_find[g_nfind++];
    memset(f, 0, sizeof *f);
    f->sev = sev; snprintf(f->id, sizeof f->id, "%s", id); snprintf(f->title, sizeof f->title, "%s", title);
    return f;
}
static int ip_valid(const char *s) {
    if (!*s || strlen(s) > 45) return 0;
    for (const char *p = s; *p; p++) if (!isxdigit((unsigned char)*p) && *p != '.' && *p != ':') return 0;
    return 1;
}
/* never block these: loopback, private, link-local, and the address we're logged in from */
static int ip_protected(const char *ip) {
    int a = 0, b = 0;
    if (sscanf(ip, "%d.%d", &a, &b) == 2 && strchr(ip, '.') && !strchr(ip, ':')) {
        if (a == 127 || a == 10 || a == 0 || (a == 172 && b >= 16 && b <= 31) || (a == 192 && b == 168) || (a == 169 && b == 254)) return 1;
    } else if (!strcmp(ip, "::1") || !strncasecmp(ip, "fe80", 4) || !strncasecmp(ip, "fc", 2) || !strncasecmp(ip, "fd", 2)) return 1;
    const char *sc = getenv("SSH_CLIENT"); if (!sc) sc = getenv("SSH_CONNECTION");
    if (sc) { size_t l = strcspn(sc, " "); if (l == strlen(ip) && !strncmp(sc, ip, l)) return 1; }
    return 0;
}

/* ---- 1. SSH brute force ---- */
typedef struct { char ip[64]; int fails; int ok; char users[120]; } SshIp;
static void check_ssh(void) {
    const char *paths[] = { getenv("SLM_AUTHLOG"), "/var/log/auth.log", "/var/log/secure", NULL };
    FILE *f = NULL; int pipe_ = 0;
    for (int i = 0; i < 3 && !f; i++) if (paths[i]) f = fopen(paths[i], "r");
    if (!f && !getenv("SLM_AUTHLOG")) {
        f = popen("journalctl -q --no-pager -o cat --since '-24h' -u ssh -u sshd 2>/dev/null", "r");
        pipe_ = 1;
    }
    if (!f) return;
    if (!pipe_) { fseek(f, 0, SEEK_END); long sz = ftell(f); if (sz > (4L << 20)) fseek(f, sz - (4L << 20), SEEK_SET); else rewind(f); }
    static SshIp t[512]; int nt = 0;
    char ln[1024];
    while (fgets(ln, sizeof ln, f)) {
        int fail = strstr(ln, "Failed password") || strstr(ln, "Invalid user") || strstr(ln, "Failed publickey") ||
                   strstr(ln, "authentication failure");
        int ok = strstr(ln, "Accepted password") || strstr(ln, "Accepted publickey") || strstr(ln, "Accepted keyboard");
        if (!fail && !ok) continue;
        char *fr = strstr(ln, " from "); if (!fr) { fr = strstr(ln, "rhost="); if (fr) fr += 6; } else fr += 6;
        if (!fr) continue;
        char ip[64]; size_t l = strcspn(fr, " \n");
        if (l == 0 || l >= sizeof ip) continue;
        memcpy(ip, fr, l); ip[l] = 0;
        if (!ip_valid(ip)) continue;
        int k; for (k = 0; k < nt && strcmp(t[k].ip, ip); k++) ;
        if (k == nt) { if (nt >= 512) continue; memset(&t[nt], 0, sizeof t[nt]); strcpy(t[nt].ip, ip); nt++; }
        if (fail) {
            t[k].fails++;
            char *u = strstr(ln, "for invalid user "); if (u) u += 17; else if ((u = strstr(ln, "Invalid user "))) u += 13; else if ((u = strstr(ln, " for "))) u += 5;
            if (u) {
                char name[40]; size_t ul = strcspn(u, " "); if (ul >= sizeof name) ul = sizeof name - 1;
                memcpy(name, u, ul); name[ul] = 0;
                if (name[0] && !strstr(t[k].users, name) && strlen(t[k].users) + ul + 3 < sizeof t[k].users) {
                    if (t[k].users[0]) strcat(t[k].users, ", ");
                    strcat(t[k].users, name);
                }
            }
        } else if (t[k].fails >= 8) t[k].ok = 1;     /* success after many failures */
    }
    if (pipe_) pclose(f); else fclose(f);
    for (int k = 0; k < nt; k++) {
        if (t[k].fails < 8) continue;
        Finding *g = t[k].ok ? gf_add(2, "T1110", "SSH brute force that SUCCEEDED") : gf_add(t[k].fails >= 50 ? 2 : 1, "T1110", "SSH brute force");
        if (!g) break;
        snprintf(g->detail, sizeof g->detail, "%d failed logins from %.63s (users tried: %.119s)%s", t[k].fails, t[k].ip,
                 t[k].users[0] ? t[k].users : "?", t[k].ok ? "; then a login from that address was ACCEPTED - treat the account as compromised" : "");
        g->act = ACT_BLOCK; snprintf(g->ip, sizeof g->ip, "%.63s", t[k].ip);
    }
}

/* ---- 2. processes ---- */
static int read_file(const char *path, char *buf, size_t sz) {
    FILE *f = fopen(path, "rb"); if (!f) return -1;
    size_t n = fread(buf, 1, sz - 1, f); fclose(f);
    buf[n] = 0; return (int)n;
}
static const char *temp_dir(const char *p) {
    static const char *td[] = { "/tmp/", "/dev/shm/", "/var/tmp/", "/run/shm/", NULL };
    for (int i = 0; td[i]; i++) if (!strncmp(p, td[i], strlen(td[i]))) return td[i];
    return NULL;
}
static void check_procs(void) {
    DIR *d = opendir("/proc"); if (!d) return;
    struct dirent *e;
    pid_t me = getpid(), parent = getppid();
    while ((e = readdir(d))) {
        if (!isdigit((unsigned char)e->d_name[0])) continue;
        int pid = atoi(e->d_name);
        if (pid <= 1 || pid == me || pid == parent) continue;
        char path[64], exe[300] = "", cmd[1024];
        snprintf(path, sizeof path, "/proc/%d/exe", pid);
        ssize_t l = readlink(path, exe, sizeof exe - 1); if (l > 0) exe[l] = 0; else exe[0] = 0;
        snprintf(path, sizeof path, "/proc/%d/cmdline", pid);
        int n = read_file(path, cmd, sizeof cmd);
        if (n <= 0) continue;
        for (int i = 0; i < n - 1; i++) if (!cmd[i]) cmd[i] = ' ';
        char low[1024]; size_t i;
        for (i = 0; cmd[i] && i < sizeof low - 1; i++) low[i] = (char)tolower((unsigned char)cmd[i]);
        low[i] = 0;
        Finding *g = NULL;
        int revsh = strstr(low, "/dev/tcp/") || strstr(low, "/dev/udp/") || strstr(low, "nc -e") || strstr(low, "ncat -e") ||
                    strstr(low, "nc -c") || (strstr(low, "socat") && strstr(low, "exec:")) ||
                    ((strstr(low, "python") || strstr(low, "perl") || strstr(low, "ruby") || strstr(low, "php")) &&
                     strstr(low, "socket") && (strstr(low, "pty") || strstr(low, "subprocess") || strstr(low, "/bin/sh") || strstr(low, "exec")));
        int miner = strstr(low, "xmrig") || strstr(low, "minerd") || strstr(low, "cpuminer") || strstr(low, "stratum+tcp") ||
                    strstr(low, "--donate-level") || strstr(low, "cryptonight") || strstr(low, "nicehash");
        if (revsh) g = gf_add(2, "T1059.004", "reverse shell");
        else if (miner) g = gf_add(2, "T1496", "crypto-miner");
        else if (strstr(exe, "/memfd:") && !strstr(exe, "runc")) g = gf_add(1, "T1620", "program running only from memory");
        else if (temp_dir(exe)) g = gf_add(strstr(exe, " (deleted)") ? 2 : 1, "T1036", "program running from a temp folder");
        if (!g) continue;
        snprintf(g->detail, sizeof g->detail, "PID %d  %.150s  (%.200s)", pid, exe[0] ? exe : "?", cmd);
        if (strstr(exe, "/memfd:")) continue;          /* report only: some runtimes do this legitimately */
        g->act = ACT_KILL; g->pid = pid; snprintf(g->file, sizeof g->file, "%s", exe);
        const char *dt = strstr(cmd, "/dev/tcp/"); if (!dt) dt = strstr(cmd, "/dev/udp/");
        if (dt) { size_t l = strcspn(dt + 9, "/ "); if (l < sizeof g->ip) { memcpy(g->ip, dt + 9, l); g->ip[l] = 0; if (!ip_valid(g->ip)) g->ip[0] = 0; } }
    }
    closedir(d);
}

/* ---- 3. network: established connections to typical C2 / mining ports ---- */
static int bad_port(int p) {
    static const int bp[] = { 4444, 4445, 1337, 31337, 5555, 6666, 6667, 6697, 9001, 3333, 14444, 14433, 45700, 7777, 8888, 9999, 12345, 0 };
    for (int i = 0; bp[i]; i++) if (bp[i] == p) return 1;
    return 0;
}
static int inode_pid(unsigned long ino) {
    DIR *d = opendir("/proc"); if (!d) return 0;
    struct dirent *e; char want[48]; snprintf(want, sizeof want, "socket:[%lu]", ino);
    int found = 0;
    while (!found && (e = readdir(d))) {
        if (!isdigit((unsigned char)e->d_name[0])) continue;
        char fdp[64]; snprintf(fdp, sizeof fdp, "/proc/%s/fd", e->d_name);
        DIR *fd = opendir(fdp); if (!fd) continue;
        struct dirent *x;
        while ((x = readdir(fd))) {
            char lp[128], tgt[64]; snprintf(lp, sizeof lp, "%s/%s", fdp, x->d_name);
            ssize_t l = readlink(lp, tgt, sizeof tgt - 1);
            if (l > 0) { tgt[l] = 0; if (!strcmp(tgt, want)) { found = atoi(e->d_name); break; } }
        }
        closedir(fd);
    }
    closedir(d);
    return found;
}
static void check_net(void) {
    const char *files[] = { "/proc/net/tcp", "/proc/net/tcp6" };
    for (int fi = 0; fi < 2; fi++) {
        FILE *f = fopen(files[fi], "r"); if (!f) continue;
        char ln[512];
        if (!fgets(ln, sizeof ln, f)) { fclose(f); continue; }
        while (fgets(ln, sizeof ln, f)) {
            char loc[64], rem[64]; unsigned st; unsigned long ino = 0;
            if (sscanf(ln, "%*d: %63s %63s %x %*s %*s %*s %*s %*s %lu", loc, rem, &st, &ino) < 4) continue;
            if (st != 1) continue;                                       /* ESTABLISHED */
            char *c = strchr(rem, ':'); if (!c) continue;
            int port = (int)strtol(c + 1, NULL, 16);
            if (!bad_port(port)) continue;
            char ip[64];
            if (fi == 0) {
                unsigned a = (unsigned)strtoul(rem, NULL, 16);
                snprintf(ip, sizeof ip, "%u.%u.%u.%u", a & 255, (a >> 8) & 255, (a >> 16) & 255, a >> 24);
            } else {
                if (!strncmp(rem, "0000000000000000FFFF0000", 24)) {   /* IPv4-mapped */
                    unsigned a = (unsigned)strtoul(rem + 24, NULL, 16);
                    snprintf(ip, sizeof ip, "%u.%u.%u.%u", a & 255, (a >> 8) & 255, (a >> 16) & 255, a >> 24);
                } else continue;
            }
            if (ip_protected(ip) && strncmp(ip, "127.", 4)) continue;
            if (!strncmp(ip, "127.", 4)) continue;
            Finding *g = gf_add(port == 3333 || port == 14444 || port == 14433 || port == 45700 ? 2 : 1, "T1571",
                                "connection to a typical attacker port");
            if (!g) break;
            int pid = ino ? inode_pid(ino) : 0;
            char exe[300] = "";
            if (pid) { char p[64]; snprintf(p, sizeof p, "/proc/%d/exe", pid); ssize_t l = readlink(p, exe, sizeof exe - 1); if (l > 0) exe[l] = 0; }
            snprintf(g->detail, sizeof g->detail, "%s:%d  (PID %d %s)", ip, port, pid, exe[0] ? exe : "?");
            g->act = ACT_BLOCK; snprintf(g->ip, sizeof g->ip, "%s", ip); g->pid = pid;
        }
        fclose(f);
    }
}

/* ---- 4. persistence: cron, ld.so.preload, UID 0, authorized_keys ---- */
static int cron_bad(const char *low) {
    return ((strstr(low, "curl") || strstr(low, "wget")) && (strstr(low, "| sh") || strstr(low, "|sh") || strstr(low, "| bash") ||
                                                          strstr(low, "|bash") || strstr(low, "bash -c"))) ||
           strstr(low, "base64 -d") || strstr(low, "base64 --decode") || strstr(low, "/dev/tcp/") || strstr(low, "xmrig") ||
           strstr(low, "/dev/shm/") || (strstr(low, "/tmp/") && (strstr(low, "chmod") || strstr(low, "./")));
}
static void cron_scan_file(const char *path) {
    FILE *f = fopen(path, "r"); if (!f) return;
    char ln[1024];
    while (fgets(ln, sizeof ln, f)) {
        const char *p = ln; while (isspace((unsigned char)*p)) p++;
        if (*p == '#' || !*p) continue;
        char low[1024]; size_t i;
        for (i = 0; ln[i] && i < sizeof low - 1; i++) low[i] = (char)tolower((unsigned char)ln[i]);
        low[i] = 0;
        if (!cron_bad(low)) continue;
        Finding *g = gf_add(2, "T1053.003", "malicious cron job");
        if (!g) break;
        ln[strcspn(ln, "\n")] = 0;
        snprintf(g->detail, sizeof g->detail, "%s: %.300s", path, ln);
        g->act = ACT_CRON; snprintf(g->file, sizeof g->file, "%s", path); snprintf(g->line, sizeof g->line, "%.399s", ln);
    }
    fclose(f);
}
static void check_persist(void) {
    const char *ov = getenv("SLM_GUARD_CRON");
    if (ov) {
        char tmp[1024]; snprintf(tmp, sizeof tmp, "%s", ov);
        for (char *t = strtok(tmp, ":"); t; t = strtok(NULL, ":")) cron_scan_file(t);
    } else {
        cron_scan_file("/etc/crontab");
        const char *dirs[] = { "/etc/cron.d", "/var/spool/cron/crontabs", "/var/spool/cron", NULL };
        for (int i = 0; dirs[i]; i++) {
            DIR *d = opendir(dirs[i]); if (!d) continue;
            struct dirent *e;
            while ((e = readdir(d))) {
                if (e->d_name[0] == '.') continue;
                char p[600]; snprintf(p, sizeof p, "%s/%s", dirs[i], e->d_name);
                struct stat st; if (stat(p, &st) == 0 && S_ISREG(st.st_mode)) cron_scan_file(p);
            }
            closedir(d);
        }
        char buf[512];
        if (read_file("/etc/ld.so.preload", buf, sizeof buf) > 0) {
            char *p = buf; while (isspace((unsigned char)*p)) p++;
            if (*p) {
                Finding *g = gf_add(2, "T1574.006", "library injected into every program");
                if (g) { p[strcspn(p, "\n")] = 0; snprintf(g->detail, sizeof g->detail, "/etc/ld.so.preload loads %.300s (rootkits use this; empty the file unless you set it)", p); }
            }
        }
        FILE *pw = fopen("/etc/passwd", "r");
        if (pw) {
            char ln[512];
            while (fgets(ln, sizeof ln, pw)) {
                char name[64]; int uid;
                if (sscanf(ln, "%63[^:]:%*[^:]:%d:", name, &uid) == 2 && uid == 0 && strcmp(name, "root")) {
                    Finding *g = gf_add(2, "T1136", "extra administrator (UID 0) account");
                    if (g) snprintf(g->detail, sizeof g->detail, "account '%s' has UID 0 (full root rights); remove it unless you created it", name);
                }
            }
            fclose(pw);
        }
        time_t now = time(NULL);
        const char *keys[] = { "/root/.ssh/authorized_keys", NULL };
        for (int i = 0; keys[i]; i++) {
            struct stat st;
            if (stat(keys[i], &st) == 0 && now - st.st_mtime < 86400) {
                Finding *g = gf_add(1, "T1098.004", "SSH keys changed in the last 24 hours");
                if (g) snprintf(g->detail, sizeof g->detail, "%s was modified recently; check every key in it is yours", keys[i]);
            }
        }
        DIR *h = opendir("/home");
        if (h) {
            struct dirent *e;
            while ((e = readdir(h))) {
                if (e->d_name[0] == '.') continue;
                char p[600]; struct stat st;
                snprintf(p, sizeof p, "/home/%s/.ssh/authorized_keys", e->d_name);
                if (stat(p, &st) == 0 && now - st.st_mtime < 86400) {
                    Finding *g = gf_add(1, "T1098.004", "SSH keys changed in the last 24 hours");
                    if (g) snprintf(g->detail, sizeof g->detail, "%s was modified recently; check every key in it is yours", p);
                }
            }
            closedir(h);
        }
    }
}

/* ---- actions ---- */
static const char *quarantine_dir(void) {
    const char *q = getenv("SLM_QUARANTINE");
    return q && q[0] ? q : "/var/lib/sentinel/quarantine";
}
static void act_describe(const Finding *f, char *out, size_t sz) {
    switch (f->act) {
    case ACT_BLOCK:
        if (ip_protected(f->ip)) snprintf(out, sz, "not blocking %s (private, loopback or your own session); investigate by hand", f->ip);
        else snprintf(out, sz, "block %s in the firewall (in and out)%s", f->ip, f->pid ? " and kill the process" : "");
        break;
    case ACT_KILL:
        snprintf(out, sz, "kill PID %d%s%s%s%s", f->pid,
                 temp_dir(f->file) || strstr(f->file, " (deleted)") ? ", keep a copy in quarantine and remove " : "",
                 temp_dir(f->file) || strstr(f->file, " (deleted)") ? f->file : "",
                 f->ip[0] && !ip_protected(f->ip) ? ", block " : "", f->ip[0] && !ip_protected(f->ip) ? f->ip : "");
        break;
    case ACT_CRON: snprintf(out, sz, "back up %s and comment out the line", f->file); break;
    default: snprintf(out, sz, "investigate by hand"); break;
    }
}
static int sh_safe(const char *s) {               /* for paths passed to the shell */
    for (const char *p = s; *p; p++) if (!isalnum((unsigned char)*p) && !strchr("/._-+@:", *p)) return 0;
    return 1;
}
static void quarantine_file(const char *path, int pid) {
    const char *q = quarantine_dir();
    char cmd[1200];
    if (!sh_safe(q)) return;
    if (!temp_dir(path) && !strstr(path, " (deleted)")) return;   /* system binaries (bash, python) stay */
    snprintf(cmd, sizeof cmd, "mkdir -p '%s' && chmod 700 '%s'", q, q);
    if (system(cmd) != 0) return;
    const char *base = strrchr(path, '/'); base = base ? base + 1 : path;
    char clean[128]; size_t k = 0;
    for (const char *p = base; *p && k < sizeof clean - 1; p++) clean[k++] = isalnum((unsigned char)*p) || *p == '.' || *p == '-' ? *p : '_';
    clean[k] = 0;
    char dst[600]; snprintf(dst, sizeof dst, "%s/%d-%s.bin", q, pid, clean);
    char src[64]; snprintf(src, sizeof src, "/proc/%d/exe", pid);
    /* copy from /proc/PID/exe: works even when the file on disk was deleted */
    FILE *in = fopen(src, "rb"), *out = in ? fopen(dst, "wb") : NULL;
    if (in && out) { char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, in)) > 0) fwrite(b, 1, n, out); }
    if (in) fclose(in);
    if (out) { fclose(out); chmod(dst, 0); printf("    saved a copy of the program to %s (permissions removed)\n", dst); }
    char p2[300]; snprintf(p2, sizeof p2, "%s", path);
    char *del = strstr(p2, " (deleted)"); if (del) *del = 0;
    if (!del && temp_dir(p2) && unlink(p2) == 0) printf("    removed %s from disk\n", p2);
}
static int block_ip(const char *ip) {
    if (!ip_valid(ip) || ip_protected(ip)) return 0;
    char cmd[1024];
    int v6 = strchr(ip, ':') != NULL;
    if (system("command -v nft >/dev/null 2>&1") == 0) {
        snprintf(cmd, sizeof cmd,
                 "nft list table inet sentinel >/dev/null 2>&1 || nft add table inet sentinel; "
                 "nft list chain inet sentinel input >/dev/null 2>&1 || nft add chain inet sentinel input '{ type filter hook input priority -10; }'; "
                 "nft list chain inet sentinel output >/dev/null 2>&1 || nft add chain inet sentinel output '{ type filter hook output priority -10; }'; "
                 "nft add rule inet sentinel input %s saddr %s drop && nft add rule inet sentinel output %s daddr %s drop",
                 v6 ? "ip6" : "ip", ip, v6 ? "ip6" : "ip", ip);
    } else {
        snprintf(cmd, sizeof cmd, "%s -I INPUT -s %s -j DROP && %s -I OUTPUT -d %s -j DROP",
                 v6 ? "ip6tables" : "iptables", ip, v6 ? "ip6tables" : "iptables", ip);
    }
    return system(cmd) == 0;
}
static int disable_cron(const Finding *f) {
    const char *q = quarantine_dir();
    if (!sh_safe(q) || !sh_safe(f->file)) return 0;
    char cmd[1400]; snprintf(cmd, sizeof cmd, "mkdir -p '%s' && cp -p '%s' '%s/cron-backup-%ld'", q, f->file, q, (long)time(NULL));
    if (system(cmd) != 0) return 0;
    FILE *in = fopen(f->file, "r"); if (!in) return 0;
    char tmp[400]; snprintf(tmp, sizeof tmp, "%s.sentinel-tmp", f->file);
    FILE *out = fopen(tmp, "w"); if (!out) { fclose(in); return 0; }
    char ln[1024]; int done = 0;
    while (fgets(ln, sizeof ln, in)) {
        char c[1024]; snprintf(c, sizeof c, "%s", ln); c[strcspn(c, "\n")] = 0;
        if (!done && !strcmp(c, f->line)) { fprintf(out, "# disabled by sentinel --guard: %s\n", c); done = 1; }
        else fputs(ln, out);
    }
    fclose(in); fclose(out);
    if (!done || rename(tmp, f->file) != 0) { unlink(tmp); return 0; }
    return 1;
}
static int confirm(const char *what, int yes) {
    if (yes || !isatty(0)) return yes;
    printf("    apply: %s? [y/N] ", what); fflush(stdout);
    char b[16]; if (!fgets(b, sizeof b, stdin)) return 0;
    return b[0] == 'y' || b[0] == 'Y';
}
static void apply_finding(const Finding *f, int yes) {
    char what[400]; act_describe(f, what, sizeof what);
    if (f->act == ACT_NONE || (f->act == ACT_BLOCK && ip_protected(f->ip))) return;
    if (!confirm(what, yes)) { printf("    skipped\n"); return; }
    if (geteuid() != 0) { printf("    needs root: run with sudo\n"); return; }
    if (f->act == ACT_BLOCK) {
        printf("    %s %s\n", block_ip(f->ip) ? "blocked" : "could not block", f->ip);
        if (f->pid > 1 && f->pid != getpid() && kill(f->pid, SIGKILL) == 0) printf("    killed PID %d\n", f->pid);
    } else if (f->act == ACT_KILL) {
        if (f->pid <= 1 || f->pid == getpid() || f->pid == getppid()) return;
        kill(f->pid, SIGSTOP);                     /* freeze it, keep a copy, then kill */
        quarantine_file(f->file, f->pid);
        printf("    %s PID %d\n", kill(f->pid, SIGKILL) == 0 ? "killed" : "could not kill", f->pid);
        if (f->ip[0] && !ip_protected(f->ip)) printf("    %s %s\n", block_ip(f->ip) ? "blocked" : "could not block", f->ip);
    } else if (f->act == ACT_CRON) {
        printf("    %s\n", disable_cron(f) ? "cron line disabled (backup in quarantine)" : "could not edit the cron file");
    }
}

/* Run every check and write a plain-text report. Returns the number of findings. */
static int guard_scan(char *out, size_t outsz) {
    g_nfind = 0;
    const char *only = getenv("SLM_GUARD_CHECKS");   /* e.g. "ssh,persist" (default: every check) */
    if (!only || strstr(only, "ssh")) check_ssh();
    if (!only || strstr(only, "proc")) check_procs();
    if (!only || strstr(only, "net")) check_net();
    if (!only || strstr(only, "persist")) check_persist();
    size_t o = 0;
#define GOUT(...) do { if (o < outsz) { int _w = snprintf(out + o, outsz - o, __VA_ARGS__); if (_w > 0) o += (size_t)_w; if (o >= outsz) o = outsz - 1; } } while (0)
    static const char *sevn[] = { "INFO", "WARNING", "CRITICAL" };
    GOUT("[attack guard] %d finding%s%s\n", g_nfind, g_nfind == 1 ? "" : "s",
         geteuid() ? " (not root: some processes and logs were not visible)" : "");
    for (int s = 2; s >= 0; s--) for (int i = 0; i < g_nfind; i++) {
        Finding *f = &g_find[i]; if (f->sev != s) continue;
        char what[400]; act_describe(f, what, sizeof what);
        GOUT("%s %s %s: %s\n  response: %s\n", sevn[f->sev], f->id, f->title, f->detail, what);
    }
    if (!g_nfind) GOUT("no signs of an attack in progress (SSH log, processes, connections, cron, preload, accounts)\n");
#undef GOUT
    return g_nfind;
}

static int guard_main(int argc, char **argv) {
    int apply = 0, yes = 0, watch = 0;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--apply")) apply = 1;
        else if (!strcmp(argv[i], "--yes")) yes = 1;
        else if (!strcmp(argv[i], "--watch") && i + 1 < argc) watch = atoi(argv[++i]);
    }
    static char rep[32768];
    static char seen[256][96]; int nseen = 0;
    for (;;) {
        guard_scan(rep, sizeof rep);
        if (!watch) fputs(rep, stdout);
        for (int i = 0; i < g_nfind; i++) {
            Finding *f = &g_find[i];
            char key[96]; snprintf(key, sizeof key, "%s|%s|%d|%.40s", f->id, f->ip, f->pid, f->file);
            int old = 0;
            for (int k = 0; k < nseen; k++) if (!strcmp(seen[k], key)) old = 1;
            if (watch) {
                if (old) continue;
                if (nseen < 256) snprintf(seen[nseen++], sizeof seen[0], "%s", key);
                time_t t = time(NULL); char ts[32]; strftime(ts, sizeof ts, "%Y-%m-%d %H:%M:%S", localtime(&t));
                char what[400]; act_describe(f, what, sizeof what);
                printf("%s  %s %s: %s\n  response: %s\n", ts, f->id, f->title, f->detail, what);
            }
            if (apply) apply_finding(f, yes);
        }
        if (!apply && g_nfind && !watch) printf("Run 'sudo ./sentinel --guard --apply' to carry out these responses (you are asked before each one).\n");
        fflush(stdout);
        if (!watch) break;
        sleep((unsigned)(watch < 5 ? 5 : watch));
    }
    return 0;
}

/* Does a chat message ask whether the machine is under attack? */
static int guard_wanted(const char *low) {
    static const char *k[] = { "under attack", "being attacked", "am i hacked", "been hacked", "i got hacked", "compromised",
        "intrusion", "intruder", "check my system", "check my server", "check this machine", "scan my system", "scan my server",
        "anything suspicious", "brute force", "brute-force", "attack guard", "live attack", "active attack", "is someone in", NULL };
    for (int i = 0; k[i]; i++) if (strstr(low, k[i])) return 1;
    return 0;
}

/* ---- MITRE ATT&CK lookup for chat (corpus/attack/attack.txt from fetch_attack.py) ----
 * A technique id (T1059.001) gives that entry; otherwise words like "defend against",
 * "mitigate", "technique" search technique names. Writes up to 2 entries into out. */
static int attack_lookup(const char *line, const char *low, char *out, size_t outsz) {
    char want[16] = "";
    for (const char *p = line; *p; p++)
        if ((*p == 'T' || *p == 't') && isdigit((unsigned char)p[1]) && isdigit((unsigned char)p[2]) && isdigit((unsigned char)p[3]) &&
            isdigit((unsigned char)p[4]) && !isalnum((unsigned char)p[5] == '.' ? p[9] : p[5]) && (p == line || !isalnum((unsigned char)p[-1]))) {
            size_t l = (p[5] == '.' && isdigit((unsigned char)p[6]) && isdigit((unsigned char)p[7]) && isdigit((unsigned char)p[8])) ? 9 : 5;
            memcpy(want, p, l); want[l] = 0; want[0] = 'T';
            break;
        }
    static const char *cue[] = { "att&ck", "attack technique", "mitre", "technique", "tactic", "defend against", "protect against",
        "defend from", "protect from", "mitigate", "mitigation", "how do i stop", "how to stop", "how do i prevent", "how to prevent",
        "how do i detect", "how to detect", "defense against", "defence against", NULL };
    int cued = 0;
    for (int i = 0; cue[i]; i++) if (strstr(low, cue[i])) cued = 1;
    if (!want[0] && !cued) return 0;
    (void)0;
    FILE *f = fopen("corpus/attack/attack.txt", "r");
    if (!f) return 0;
    /* query words: 4+ letters, not filler */
    static const char *stop[] = { "what", "does", "with", "from", "that", "this", "have", "they", "about", "against", "defend", "protect",
        "mitigate", "mitigation", "mitigations", "technique", "techniques", "tactic", "mitre", "attack", "attacks", "attacker", "attackers",
        "stop", "prevent", "detect", "defense", "defence", "should", "would", "could", "there", "their", "using", "into", "when", "which",
        "where", "explain", "tell", "work", "works", "used", "network", "system", "systems", "file", "files", "data", "computer",
        "machine", "server", "my", "make", "keep", "safe", "against", "best", "ways", NULL };
    /* everyday words -> the technique they mean */
    static const struct { const char *w, *id; } alias[] = { {"ransomware","T1486"}, {"keylog","T1056.001"}, {"phish","T1566"},
        {"miner","T1496"}, {"mining","T1496"}, {"cryptojack","T1496"}, {"brute","T1110"}, {"password spray","T1110.003"},
        {"reverse shell","T1059.004"}, {"mimikatz","T1003"}, {"rootkit","T1014"}, {"ddos","T1498"}, {"denial of service","T1498"},
        {"sql injection","T1190"}, {"web shell","T1505.003"}, {"webshell","T1505.003"}, {"supply chain","T1195"}, {"exfiltrat","T1041"},
        {"watering hole","T1189"}, {"drive-by","T1189"}, {"usb","T1091"}, {"dns tunnel","T1071.004"}, {"macro","T1204.002"},
        {"privilege escalation","T1068"}, {"rdp","T1021.001"}, {"pass the hash","T1550.002"}, {"pass-the-hash","T1550.002"},
        {"kerberoast","T1558.003"}, {"golden ticket","T1558.001"}, {"lateral movement","T1021"}, {"shadow cop","T1490"},
        {"cookie theft","T1539"}, {"session hijack","T1563"}, {"spearphish","T1566.001"}, {"typosquat","T1583.001"}, {NULL,NULL} };
    char boost[4][16]; int nb = 0;
    for (int i = 0; alias[i].w && nb < 4; i++) if (strstr(low, alias[i].w)) snprintf(boost[nb++], sizeof boost[0], "%s", alias[i].id);
    char words[12][32]; int nw = 0;
    for (const char *p = low; *p && nw < 12; ) {
        while (*p && !isalpha((unsigned char)*p)) p++;
        const char *s = p; while (isalpha((unsigned char)*p)) p++;
        size_t l = (size_t)(p - s);
        if (l < 4 || l >= 32) continue;
        char w[32]; memcpy(w, s, l); w[l] = 0;
        int skip = 0; for (int i = 0; stop[i]; i++) if (!strcmp(w, stop[i])) skip = 1;
        /* crude stem so "keyloggers" meets "Keylogging", "encrypting" meets "Encrypted" */
        static const char *suf[] = { "ers", "ing", "ed", "er", "es", "s", NULL };
        for (int i = 0; suf[i]; i++) { size_t sl = strlen(suf[i]); if (l > sl + 4 && !strcmp(w + l - sl, suf[i])) { w[l - sl] = 0; break; } }
        if (!skip) strcpy(words[nw++], w);
    }
    static char ent[8192], best[2][8192]; int bs[2] = { 0, 0 };
    size_t el = 0; int c, prev = '\n', got = 0;
    best[0][0] = best[1][0] = 0;
    for (;;) {
        c = fgetc(f);
        if (c == EOF || (c == '\n' && prev == '\n')) {
            ent[el] = 0;
            if (el) {
                size_t nl = strcspn(ent, "\n");
                if (want[0]) {
                    size_t wl = strlen(want);
                    if (!strncmp(ent, want, wl) && ent[wl] == ' ') { snprintf(best[0], sizeof best[0], "%s", ent); bs[0] = 99; got = 1; }
                } else {
                    char name[256]; size_t k;
                    for (k = 0; k < nl && k < sizeof name - 1; k++) name[k] = (char)tolower((unsigned char)ent[k]);
                    name[k] = 0;
                    int sc = 0;
                    for (int i = 0; i < nb; i++) { size_t bl = strlen(boost[i]); if (!strncmp(ent, boost[i], bl) && ent[bl] == ' ') sc += 6; }
                    for (int i = 0; i < nw; i++) if (strstr(name, words[i])) sc += 2;
                    if (sc) for (int i = 0; i < nw; i++) if (strcasestr(ent + nl, words[i])) sc++;
                    if (sc > bs[0]) { memcpy(best[1], best[0], sizeof best[0]); bs[1] = bs[0]; snprintf(best[0], sizeof best[0], "%s", ent); bs[0] = sc; }
                    else if (sc > bs[1]) { snprintf(best[1], sizeof best[1], "%s", ent); bs[1] = sc; }
                }
            }
            el = 0;
            if (c == EOF || got) break;
        } else if (el < sizeof ent - 1) ent[el++] = (char)c;
        prev = c;
    }
    fclose(f);
    if (!bs[0]) return 0;
    snprintf(out, outsz, "[MITRE ATT&CK] %s:\n%s\n%s%s", want[0] ? "exact entry" : "matching techniques", best[0],
             !want[0] && bs[1] >= 2 && bs[1] * 2 >= bs[0] ? "\n" : "", !want[0] && bs[1] >= 2 && bs[1] * 2 >= bs[0] ? best[1] : "");
    return 1;
}
