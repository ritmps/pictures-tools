import Foundation

// Usage: gdrive-hydrate [--evict] [--timeout 60] [path ...]
// If no paths given on CLI, reads newline-delimited paths from stdin.

var evictMode = false
var timeoutSec: Double = 60.0
var paths: [String] = []

var i = 1
while i < CommandLine.arguments.count {
    let arg = CommandLine.arguments[i]
    if arg == "--evict" {
        evictMode = true
    } else if arg == "--timeout", i + 1 < CommandLine.arguments.count {
        i += 1
        timeoutSec = Double(CommandLine.arguments[i]) ?? 60.0
    } else {
        paths.append(arg)
    }
    i += 1
}

if paths.isEmpty {
    while let line = readLine() {
        let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmed.isEmpty {
            paths.append(trimmed)
        }
    }
}

let fm = FileManager.default

func isLocal(_ path: String) -> Bool {
    var st = stat()
    if lstat(path, &st) != 0 { return false }
    return st.st_size == 0 || st.st_blocks > 0
}

if evictMode {
    var ok = 0
    var fail = 0
    for p in paths {
        let url = URL(fileURLWithPath: p)
        do {
            try fm.evictUbiquitousItem(at: url)
            ok += 1
        } catch {
            fail += 1
            fputs("EVICT_ERR \(p): \(error.localizedDescription)\n", stderr)
        }
    }
    print("Evicted: \(ok), Errors: \(fail)")
    exit(0)
}

// Request downloads for all non-local files
var pending: [String] = []
var alreadyLocal = 0
var reqErrors = 0

for p in paths {
    if isLocal(p) {
        alreadyLocal += 1
        continue
    }
    let url = URL(fileURLWithPath: p)
    do {
        try fm.startDownloadingUbiquitousItem(at: url)
        pending.append(p)
    } catch {
        reqErrors += 1
        fputs("REQ_ERR \(p): \(error.localizedDescription)\n", stderr)
    }
}

let deadline = Date().addingTimeInterval(timeoutSec)
var hydrated = 0

while !pending.isEmpty && Date() < deadline {
    var stillPending: [String] = []
    for p in pending {
        if isLocal(p) {
            hydrated += 1
        } else {
            stillPending.append(p)
        }
    }
    pending = stillPending
    if !pending.isEmpty {
        Thread.sleep(forTimeInterval: 0.25)
    }
}

print("Already local: \(alreadyLocal), Hydrated: \(hydrated), Timed out: \(pending.count), Errors: \(reqErrors)")
if !pending.isEmpty {
    for p in pending.prefix(10) {
        fputs("TIMEOUT \(p)\n", stderr)
    }
}
