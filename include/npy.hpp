/*
 * npy.hpp
 * Header-only library for reading and writing numpy .npy files in C++
 *
 * Based on: https://github.com/llohse/libnpy
 */

#ifndef NPY_HPP
#define NPY_HPP

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace npy {

    // Forward declarations
    void write_header(std::ostream& os, const std::vector<size_t>& shape, size_t word_size, bool fortran_order);
    
    struct HeaderInfo {
        bool fortran_order;
        size_t word_size;
        std::vector<size_t> shape;
    };
    
    HeaderInfo read_header(std::istream& is);

    // Template function to read a .npy file into a std::vector
    template <typename T>
    std::vector<T> read_npy(const std::string& filename, std::vector<size_t>& shape) {
        std::ifstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file: " + filename);
        }
        
        HeaderInfo info = read_header(file);
        
        shape = info.shape;
        
        // Calculate the number of elements
        size_t total_elements = 1;
        for (size_t dim : shape) {
            total_elements *= dim;
        }
        
        std::vector<T> data(total_elements * info.word_size / sizeof(T));
        file.read(reinterpret_cast<char*>(data.data()), total_elements * info.word_size);
        
        if (!file.good()) {
            throw std::runtime_error("Error reading file: " + filename);
        }
        
        // If fortran_order, we need to transpose the data
        if (info.fortran_order) {
            // For now, just return the data as-is
            // Proper handling would require transposing
            std::cerr << "Warning: Fortran order not fully supported yet" << std::endl;
        }
        
        return data;
    }

    // Template function to write a std::vector to a .npy file
    template <typename T>
    void write_npy(const std::string& filename, const std::vector<T>& data, const std::vector<size_t>& shape, bool fortran_order = false) {
        std::ofstream file(filename, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open file for writing: " + filename);
        }
        
        write_header(file, shape, sizeof(T), fortran_order);
        
        file.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(T));
        
        if (!file.good()) {
            throw std::runtime_error("Error writing file: " + filename);
        }
    }
    
    // Overload for 1D vectors
    template <typename T>
    void write_npy(const std::string& filename, const std::vector<T>& data, bool fortran_order = false) {
        std::vector<size_t> shape = { data.size() };
        write_npy(filename, data, shape, fortran_order);
    }

    // Helper function to read header
    inline HeaderInfo read_header(std::istream& is) {
        // Magic string: "\x93NUMPY"
        char magic[6];
        is.read(magic, 6);
        
        if (magic[0] != '\x93' || magic[1] != 'N' || magic[2] != 'U' || 
            magic[3] != 'M' || magic[4] != 'P' || magic[5] != 'Y') {
            throw std::runtime_error("Invalid .npy file: magic bytes don't match");
        }
        
        // Version major and minor
        uint8_t ver_maj, ver_min;
        is.read(reinterpret_cast<char*>(&ver_maj), 1);
        is.read(reinterpret_cast<char*>(&ver_min), 1);
        
        uint16_t header_len;
        size_t start_pos = 10; // After magic (6) + version (2)
        
        if (ver_maj == 1) {
            is.read(reinterpret_cast<char*>(&header_len), 2);
            start_pos += 2;
        } else if (ver_maj == 2) {
            is.read(reinterpret_cast<char*>(&header_len), 4);
            start_pos += 4;
        } else {
            throw std::runtime_error("Unknown .npy version: " + std::to_string(ver_maj));
        }
        
        // Read header string
        std::string header(header_len, '\0');
        is.read(&header[0], header_len);
        
        // Parse header to find dtype and shape
        HeaderInfo info;
        info.fortran_order = false;
        info.word_size = 8; // Default
        
        // Check for Fortran order
        if (header.find("'fortran_order': True") != std::string::npos ||
            header.find("\"fortran_order\": True") != std::string::npos) {
            info.fortran_order = true;
        }
        
        // Find dtype
        size_t descr_pos = header.find("'descr'");
        if (descr_pos == std::string::npos) {
            descr_pos = header.find("\"descr\"");
        }
        
        if (descr_pos != std::string::npos) {
            size_t start_quote = header.find('\'', descr_pos + 7);
            size_t end_quote = header.find('\'', start_quote + 1);
            if (start_quote != std::string::npos && end_quote != std::string::npos) {
                std::string dtype_str = header.substr(start_quote + 1, end_quote - start_quote - 1);
                // dtype format: '<f4', '>f4', etc.
                if (dtype_str.size() >= 3) {
                    if (dtype_str[1] == 'f' || dtype_str[1] == 'd') {
                        info.word_size = std::stoul(dtype_str.substr(2));
                    }
                }
            }
        }
        
        // Find shape
        size_t shape_pos = header.find("'shape'");
        if (shape_pos == std::string::npos) {
            shape_pos = header.find("\"shape\"");
        }
        
        if (shape_pos != std::string::npos) {
            size_t paren_start = header.find('(', shape_pos);
            size_t paren_end = header.find(')', paren_start);
            
            if (paren_start != std::string::npos && paren_end != std::string::npos) {
                std::string shape_str = header.substr(paren_start + 1, paren_end - paren_start - 1);
                std::stringstream ss(shape_str);
                std::string token;
                
                while (std::getline(ss, token, ',')) {
                    // Remove whitespace
                    token.erase(token.begin(), std::find_if(token.begin(), token.end(), [](int ch) {
                        return !std::isspace(ch);
                    }));
                    token.erase(std::find_if(token.rbegin(), token.rend(), [](int ch) {
                        return !std::isspace(ch);
                    }).base(), token.end());
                    
                    if (!token.empty()) {
                        info.shape.push_back(std::stoul(token));
                    }
                }
            }
        }
        
        return info;
    }

    // Helper function to write header
    inline void write_header(std::ostream& os, const std::vector<size_t>& shape, size_t word_size, bool fortran_order) {
        // Magic string
        os << "\x93NUMPY";
        
        // Version
        uint8_t ver_maj = 1;
        uint8_t ver_min = 0;
        os.write(reinterpret_cast<char*>(&ver_maj), 1);
        os.write(reinterpret_cast<char*>(&ver_min), 1);
        
        // Build header string
        std::stringstream ss;
        ss << "{'descr': '<f" << word_size << "', "
           << "'fortran_order': " << (fortran_order ? "True" : "False") << ", "
           << "'shape': (";
        
        for (size_t i = 0; i < shape.size(); i++) {
            ss << shape[i];
            if (i < shape.size() - 1) ss << ", ";
        }
        
        // Special case for single-element tuples
        if (shape.size() == 1) ss << ",";
        
        ss << "), 'version': (1, 0)}";
        
        // Pad header to be multiple of 16 bytes (including the 2-byte length)
        size_t header_len = ss.str().size() + 2; // +2 for the length field
        size_t pad_len = 16 - (header_len % 16);
        if (pad_len < 16) {
            ss << std::string(pad_len, ' ');
        }
        
        std::string header_str = ss.str();
        uint16_t header_len16 = static_cast<uint16_t>(header_str.size());
        
        os.write(reinterpret_cast<char*>(&header_len16), 2);
        os << header_str;
    }

} // namespace npy

#endif // NPY_HPP