// Start Qt in the app process so the Dock keeps the app's name and icon.
#include <mach-o/dyld.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

extern int Py_BytesMain(int, char **);

int main(int argc, char **argv) {
    char exe[PATH_MAX], home[PATH_MAX];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) || !realpath(exe, home)) return 1;
    *strrchr(home, '/') = 0;
    *strrchr(home, '/') = 0;
    if (strlcat(home, "/Resources", sizeof(home)) >= sizeof(home)) return 1;
    setenv("PYTHONHOME", home, 1);
    unsetenv("PYTHONPATH");
    setenv("PYTHONNOUSERSITE", "1", 1);
    setenv("PYTHONDONTWRITEBYTECODE", "1", 1);
    setenv("PYTHONSAFEPATH", "1", 1);
    char **args = calloc(argc + 3, sizeof(char *));
    if (!args) return 1;
    args[0] = exe;
    args[1] = "-m";
    args[2] = "kukkiri_mac";
    for (int i = 1; i < argc; i++) args[i + 2] = argv[i];
    return Py_BytesMain(argc + 2, args);
}
