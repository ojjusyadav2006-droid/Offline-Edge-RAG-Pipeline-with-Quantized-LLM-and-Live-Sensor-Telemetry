#pragma once
#include <cstdint>
#include <vector>
#include <array>
#include <string>
#include <stdexcept>
#include <cstring>
#include <cmath>
#include <chrono>
#include <thread>
#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#ifdef __linux__
#  include <linux/spi/spidev.h>
#  include <linux/i2c-dev.h>
#endif
#include "config.h"

struct SensorFrame {
    float temperature_c;
    float pressure_hpa;
    float accel_x_g, accel_y_g, accel_z_g;
    float humidity_pct;
    uint64_t timestamp_us;
};

using EmbeddingMatrix = std::vector<float>;

// ── SPI ─────────────────────────────────────────────────────────────────────
class SPIReader {
public:
    explicit SPIReader(const std::string& device = SPI_DEVICE) : fd_(-1), device_(device) {}
    ~SPIReader() { if (fd_ > 0) ::close(fd_); }

    void open() {
#ifdef __linux__
        fd_ = ::open(device_.c_str(), O_RDWR);
        if (fd_ >= 0) {
            uint8_t mode = SPI_MODE_0, bits = 8; uint32_t speed = 1000000;
            ioctl(fd_, SPI_IOC_WR_MODE, &mode);
            ioctl(fd_, SPI_IOC_WR_BITS_PER_WORD, &bits);
            ioctl(fd_, SPI_IOC_WR_MAX_SPEED_HZ, &speed);
        }
#endif
    }

    SensorFrame read() {
        uint8_t buf[SENSOR_BUF_LEN] = {};
        bool use_hw = false;
#ifdef __linux__
        if (fd_ >= 0) {
            ssize_t n = ::read(fd_, buf, sizeof(buf));
            use_hw = (n >= 12);
        }
#endif
        if (!use_hw) {
            static float t = 25.0f; t += 0.1f;
            int16_t rt = (int16_t)(t*100); uint16_t rp = 10132;
            int16_t ax = 10, ay = -5, az = 980; uint16_t rh = 5500;
            std::memcpy(buf+0,&rt,2); std::memcpy(buf+2,&rp,2);
            std::memcpy(buf+4,&ax,2); std::memcpy(buf+6,&ay,2);
            std::memcpy(buf+8,&az,2); std::memcpy(buf+10,&rh,2);
        }
        SensorFrame f{}; int16_t rt,ax,ay,az; uint16_t rp,rh;
        std::memcpy(&rt,buf+0,2); std::memcpy(&rp,buf+2,2);
        std::memcpy(&ax,buf+4,2); std::memcpy(&ay,buf+6,2);
        std::memcpy(&az,buf+8,2); std::memcpy(&rh,buf+10,2);
        f.temperature_c=rt*0.01f; f.pressure_hpa=rp*0.1f;
        f.accel_x_g=ax*0.001f; f.accel_y_g=ay*0.001f; f.accel_z_g=az*0.001f;
        f.humidity_pct=rh*0.01f;
        f.timestamp_us=std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        return f;
    }
private:
    int fd_; std::string device_;
};

// ── I2C ─────────────────────────────────────────────────────────────────────
class I2CReader {
public:
    explicit I2CReader(const std::string& device = I2C_DEVICE, uint8_t addr = 0x76)
        : fd_(-1), device_(device), addr_(addr) {}
    ~I2CReader() { if (fd_ > 0) ::close(fd_); }

    void open() {
#ifdef __linux__
        fd_ = ::open(device_.c_str(), O_RDWR);
        if (fd_ >= 0 && ioctl(fd_, I2C_SLAVE, addr_) < 0) { ::close(fd_); fd_ = -1; }
#endif
    }

    SensorFrame read() {
        SensorFrame f{};
        bool use_hw = false;
#ifdef __linux__
        if (fd_ >= 0) {
            uint8_t reg = 0xF7;
            if (::write(fd_, &reg, 1) == 1) {
                uint8_t buf[6]={};
                if (::read(fd_, buf, 6) == 6) {
                    int32_t rp=((int32_t)buf[0]<<12)|((int32_t)buf[1]<<4)|(buf[2]>>4);
                    int32_t rt=((int32_t)buf[3]<<12)|((int32_t)buf[4]<<4)|(buf[5]>>4);
                    f.temperature_c=rt/5120.0f; f.pressure_hpa=rp/25600.0f;
                    use_hw = true;
                }
            }
        }
#endif
        if (!use_hw) {
            static float t = 25.5f; t += 0.05f;
            f.temperature_c = t; f.pressure_hpa = 1013.25f + std::sin(t*0.01f)*2.0f;
        }
        f.timestamp_us=std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        return f;
    }
private:
    int fd_; std::string device_; uint8_t addr_;
};

// ── Projection ───────────────────────────────────────────────────────────────
inline std::array<float, EMBED_SENSOR_DIM> frame_to_embedding(const SensorFrame& f) {
    float ch[8];
    ch[0]=(f.temperature_c-25.0f)/20.0f; ch[1]=(f.pressure_hpa-1013.0f)/50.0f;
    ch[2]=f.accel_x_g/2.0f; ch[3]=f.accel_y_g/2.0f; ch[4]=f.accel_z_g/2.0f;
    ch[5]=(f.humidity_pct-50.0f)/50.0f;
    ch[6]=std::sqrt(ch[2]*ch[2]+ch[3]*ch[3]+ch[4]*ch[4]);
    ch[7]=ch[0]*ch[5];
    static constexpr float W[EMBED_SENSOR_DIM][8] = {
        {0.354f,0.354f,0.354f,0.354f,0.354f,0.354f,0.354f,0.354f},
        {0.707f,-0.707f,0.f,0.f,0.f,0.f,0.f,0.f},
        {0.f,0.f,0.577f,0.577f,0.577f,0.f,0.f,0.f},
        {0.5f,0.5f,-0.5f,-0.5f,0.f,0.f,0.f,0.f},
        {0.f,0.f,0.f,0.f,0.f,0.707f,0.707f,0.f},
        {0.408f,0.408f,0.408f,-0.408f,-0.408f,0.408f,0.f,0.f},
        {0.f,0.f,0.707f,-0.707f,0.f,0.f,0.f,0.f},
        {0.577f,0.f,0.f,0.f,0.577f,0.f,0.f,0.577f},
        {0.f,0.577f,0.f,0.577f,0.f,0.577f,0.f,0.f},
        {0.5f,-0.5f,0.f,0.f,0.5f,-0.5f,0.f,0.f},
        {0.f,0.f,0.f,0.f,0.f,0.f,0.707f,-0.707f},
        {0.408f,0.f,-0.408f,0.408f,0.f,-0.408f,0.408f,0.f},
        {0.f,0.408f,0.408f,0.f,-0.408f,0.408f,0.f,-0.408f},
        {0.707f,0.f,0.f,0.707f,0.f,0.f,0.f,0.f},
        {0.f,0.f,0.408f,0.f,0.408f,0.408f,0.408f,0.408f},
        {0.577f,0.577f,0.f,0.f,0.f,0.f,-0.577f,0.f},
    };
    std::array<float,EMBED_SENSOR_DIM> out{};
    for (int d=0;d<EMBED_SENSOR_DIM;++d) {
        float v=0.f; for (int c=0;c<8;++c) v+=W[d][c]*ch[c];
        out[d]=std::tanh(v);
    }
    return out;
}

// ── Pipeline ─────────────────────────────────────────────────────────────────
class SensorIngestionPipeline {
public:
    SensorIngestionPipeline() { spi_.open(); i2c_.open(); }

    EmbeddingMatrix collect(int n_frames) {
        EmbeddingMatrix mat;
        mat.reserve(n_frames * EMBED_SENSOR_DIM);
        const auto interval = std::chrono::microseconds(1000000 / SENSOR_POLL_HZ);
        for (int i = 0; i < n_frames; ++i) {
            auto t0 = std::chrono::steady_clock::now();
            SensorFrame sf = spi_.read();
            SensorFrame if2 = i2c_.read();
            sf.temperature_c = if2.temperature_c;
            sf.pressure_hpa  = if2.pressure_hpa;
            auto emb = frame_to_embedding(sf);
            for (float v : emb) mat.push_back(v);
            auto elapsed = std::chrono::steady_clock::now() - t0;
            if (elapsed < interval) std::this_thread::sleep_for(interval - elapsed);
        }
        return mat;
    }
private:
    SPIReader spi_; I2CReader i2c_;
};
