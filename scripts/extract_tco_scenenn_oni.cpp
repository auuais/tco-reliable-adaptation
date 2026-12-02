// Selective SceneNN frame extraction using OpenNI 1.5 and the publisher's sync procedure.
// See https://hkust-vgd.ust.hk/scenenn/main/tools/PlaybackSync.cpp.
#include <XnCppWrapper.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>

void require_ok(XnStatus status, const char* operation) {
    if (status != XN_STATUS_OK) {
        throw std::runtime_error(std::string(operation) + ": " + xnGetStatusString(status));
    }
}

void write_pixels(const std::string& filename, const void* data, std::size_t bytes) {
    std::ofstream output(filename, std::ios::binary);
    output.write(static_cast<const char*>(data), bytes);
    if (!output) throw std::runtime_error("Cannot write " + filename);
}

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: extract_tco_scenenn_oni recording.oni indices.txt output_directory\n";
        return 2;
    }
    try {
        std::set<int> selected;
        std::ifstream indices(argv[2]);
        for (int index; indices >> index;) selected.insert(index);
        if (selected.empty() || *selected.begin() < 0) throw std::runtime_error("Missing or invalid zero-based frame indices");

        xn::Context context;
        require_ok(context.Init(), "OpenNI context");
        xn::Player player;
        require_ok(context.OpenFileRecording(argv[1], player), "OpenNI recording");
        require_ok(player.SetRepeat(false), "OpenNI repeat");
        require_ok(player.SetPlaybackSpeed(0), "OpenNI playback speed");
        xn::DepthGenerator depth;
        xn::ImageGenerator rgb;
        require_ok(context.FindExistingNode(XN_NODE_TYPE_DEPTH, depth), "Depth stream");
        require_ok(context.FindExistingNode(XN_NODE_TYPE_IMAGE, rgb), "RGB stream");

        const int last = *selected.rbegin();
        for (int index = 0; index <= last; ++index) {
            xn::DepthMetaData depth_frame;
            xn::ImageMetaData rgb_frame;
            const auto update_depth = [&]() {
                require_ok(depth.WaitAndUpdateData(), "Depth update");
                depth.GetMetaData(depth_frame);
            };
            const auto update_rgb = [&]() {
                require_ok(rgb.WaitAndUpdateData(), "RGB update");
                rgb.GetMetaData(rgb_frame);
            };
            update_depth();
            update_rgb();
            while (std::llabs(static_cast<std::int64_t>(rgb_frame.Timestamp()) -
                              static_cast<std::int64_t>(depth_frame.Timestamp())) > 33000) {
                if (rgb_frame.Timestamp() > depth_frame.Timestamp()) update_depth();
                else update_rgb();
            }
            if (!selected.count(index)) continue;
            if (depth_frame.XRes() != 640 || depth_frame.YRes() != 480 || rgb_frame.XRes() != 640 ||
                rgb_frame.YRes() != 480 || rgb_frame.PixelFormat() != XN_PIXEL_FORMAT_RGB24 ||
                depth_frame.DataSize() != 640 * 480 * 2 || rgb_frame.DataSize() != 640 * 480 * 3) {
                throw std::runtime_error("Unexpected SceneNN Asus stream size or pixel format");
            }
            const std::string name = std::string(argv[3]) + "/" + std::to_string(index);
            write_pixels(name + ".rgb", rgb_frame.RGB24Data(), rgb_frame.DataSize());
            write_pixels(name + ".depth", depth_frame.Data(), depth_frame.DataSize());
            std::cout << index << ' ' << rgb_frame.FrameID() << ' ' << depth_frame.FrameID() << ' '
                      << rgb_frame.Timestamp() << ' ' << depth_frame.Timestamp() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
