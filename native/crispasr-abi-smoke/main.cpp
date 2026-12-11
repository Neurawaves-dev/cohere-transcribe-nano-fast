#include <crispasr.h>
#include <crispasr_session.h>

#include <cstdio>

int main() {
    const char* version = whisper_version();
    if (version == nullptr) {
        std::fprintf(stderr, "whisper_version returned null\n");
        return 1;
    }

    const int progress = crispasr_get_progress();
    std::printf("CrispASR C ABI loaded from C++: version=%s progress=%d\n", version, progress);
    return 0;
}
