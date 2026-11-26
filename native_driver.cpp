#include "vc/core/util/InpaintSurface.hpp"
#include <iomanip>
#include <iostream>

int main() {
    int rows, cols;
    double unit;
    std::cout << std::setprecision(10);
    while (std::cin >> rows >> cols >> unit) {
        cv::Mat_<cv::Vec3f> points(rows,cols);
        for (auto& v : points) {
            if (!(std::cin >> v[0] >> v[1] >> v[2])) return 2;
        }
        const int filled = vc::core::util::inpaintSurfaceHoles(points,unit);
        std::cout << filled << '\n';
        for (const auto& v : points) std::cout << v[0] << ' ' << v[1] << ' ' << v[2] << '\n';
    }
    return 0;
}
