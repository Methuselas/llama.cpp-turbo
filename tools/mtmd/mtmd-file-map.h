#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

// read-only mapping of a file: the OS reads the pages on demand and can drop them when RAM is short
struct mtmd_file_map {
    void * data = nullptr;
    size_t size = 0;

    explicit mtmd_file_map(const std::string & path) {
#ifdef _WIN32
        const int len = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
        std::wstring wpath(len > 0 ? len : 1, 0);
        MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, &wpath[0], len);
        HANDLE file = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("failed to open " + path);
        }
        LARGE_INTEGER file_size = {};
        HANDLE mapping = GetFileSizeEx(file, &file_size) ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        CloseHandle(file);
        if (mapping) {
            data = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
            CloseHandle(mapping);
        }
        size = (size_t) file_size.QuadPart;
#else
        const int fd = open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            throw std::runtime_error("failed to open " + path);
        }
        struct stat st = {};
        if (fstat(fd, &st) == 0) {
            size = (size_t) st.st_size;
            void * addr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
            data = addr == MAP_FAILED ? nullptr : addr;
        }
        close(fd);
#endif
        if (!data) {
            throw std::runtime_error("failed to map " + path);
        }
    }

    mtmd_file_map(const mtmd_file_map &) = delete;
    mtmd_file_map & operator=(const mtmd_file_map &) = delete;

    ~mtmd_file_map() {
#ifdef _WIN32
        UnmapViewOfFile(data);
#else
        munmap(data, size);
#endif
    }
};
