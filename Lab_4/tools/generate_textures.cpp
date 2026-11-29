// Генератор процедурных текстур для лабораторной работы №3.
//
// Создаёт в каталоге textures/ наборы <имя>_albedo.png, <имя>_specular.png и
// (для светящихся материалов) <имя>_emissive.png. Шум Перлина периодический,
// поэтому текстуры бесшовно тайлятся (режим адресации REPEAT).
//
// Без сторонних библиотек: PNG записывается собственным кодировщиком
// (несжатые deflate-блоки). Запуск: generate_textures [каталог_вывода]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#ifndef DEFAULT_OUTPUT_DIR
#define DEFAULT_OUTPUT_DIR "textures"
#endif

namespace {

constexpr int kSize = 512;
constexpr double kPi = 3.14159265358979323846;

using Vec3 = std::array<double, 3>;

// ---------------------------------------------------------------------------
// Детерминированный генератор случайных чисел (splitmix64)
// ---------------------------------------------------------------------------
class Rng {
public:
  explicit Rng(uint64_t seed) : state_(seed) {}
  double uniform() { // [0, 1)
    state_ += 0x9E3779B97F4A7C15ull;
    uint64_t z = state_;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z ^= z >> 31;
    return static_cast<double>(z >> 11) / 9007199254740992.0;
  }

private:
  uint64_t state_;
};

// ---------------------------------------------------------------------------
// Изображение и запись PNG
// ---------------------------------------------------------------------------
struct Image {
  int size = kSize;
  std::vector<Vec3> px;
  Image() : px(static_cast<size_t>(kSize) * kSize, Vec3{0, 0, 0}) {}
  Vec3 &at(int x, int y) { return px[static_cast<size_t>(y) * size + x]; }
};

uint32_t crc32(const uint8_t *data, size_t len, uint32_t crc = 0) {
  static uint32_t table[256];
  static bool ready = false;
  if (!ready) {
    for (uint32_t i = 0; i < 256; i++) {
      uint32_t c = i;
      for (int k = 0; k < 8; k++)
        c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
      table[i] = c;
    }
    ready = true;
  }
  crc = ~crc;
  for (size_t i = 0; i < len; i++)
    crc = table[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
  return ~crc;
}

void put32(std::vector<uint8_t> &out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v >> 24));
  out.push_back(static_cast<uint8_t>(v >> 16));
  out.push_back(static_cast<uint8_t>(v >> 8));
  out.push_back(static_cast<uint8_t>(v));
}

void writeChunk(std::vector<uint8_t> &out, const char type[4],
                const std::vector<uint8_t> &data) {
  put32(out, static_cast<uint32_t>(data.size()));
  std::vector<uint8_t> body(type, type + 4);
  body.insert(body.end(), data.begin(), data.end());
  out.insert(out.end(), body.begin(), body.end());
  put32(out, crc32(body.data(), body.size()));
}

bool writePng(const std::filesystem::path &path, const std::vector<uint8_t> &rgb,
              int w, int h) {
  // Сырые данные: байт фильтра 0 + строка RGB
  std::vector<uint8_t> raw;
  raw.reserve(static_cast<size_t>(h) * (1 + w * 3));
  for (int y = 0; y < h; y++) {
    raw.push_back(0);
    raw.insert(raw.end(), rgb.begin() + static_cast<size_t>(y) * w * 3,
               rgb.begin() + static_cast<size_t>(y + 1) * w * 3);
  }

  // zlib-поток из несжатых блоков
  std::vector<uint8_t> z = {0x78, 0x01};
  size_t pos = 0;
  while (pos < raw.size()) {
    const size_t n = std::min<size_t>(65535, raw.size() - pos);
    const bool last = pos + n >= raw.size();
    z.push_back(last ? 1 : 0);
    z.push_back(static_cast<uint8_t>(n & 0xFF));
    z.push_back(static_cast<uint8_t>(n >> 8));
    z.push_back(static_cast<uint8_t>(~n & 0xFF));
    z.push_back(static_cast<uint8_t>((~n >> 8) & 0xFF));
    z.insert(z.end(), raw.begin() + pos, raw.begin() + pos + n);
    pos += n;
  }
  uint32_t a = 1, b = 0; // Adler-32
  for (uint8_t v : raw) {
    a = (a + v) % 65521;
    b = (b + a) % 65521;
  }
  put32(z, (b << 16) | a);

  std::vector<uint8_t> out = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
  std::vector<uint8_t> ihdr;
  put32(ihdr, static_cast<uint32_t>(w));
  put32(ihdr, static_cast<uint32_t>(h));
  ihdr.insert(ihdr.end(), {8, 2, 0, 0, 0}); // 8 бит, RGB
  writeChunk(out, "IHDR", ihdr);
  writeChunk(out, "IDAT", z);
  writeChunk(out, "IEND", {});

  std::FILE *f = std::fopen(path.string().c_str(), "wb");
  if (!f)
    return false;
  const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

std::filesystem::path output_dir;

void save(const std::string &name, const std::string &kind, Image &img) {
  std::vector<uint8_t> rgb;
  rgb.reserve(img.px.size() * 3);
  for (const Vec3 &p : img.px)
    for (double c : p)
      rgb.push_back(static_cast<uint8_t>(std::clamp(c, 0.0, 1.0) * 255.0));
  const auto path = output_dir / (name + "_" + kind + ".png");
  if (!writePng(path, rgb, img.size, img.size))
    std::cerr << "Не удалось записать " << path << '\n';
  else
    std::cout << "  " << path.string() << '\n';
}

// ---------------------------------------------------------------------------
// Шум
// ---------------------------------------------------------------------------
using Field = std::vector<double>; // kSize * kSize

double fade(double t) { return t * t * t * (t * (t * 6 - 15) + 10); }

// Периодический шум Перлина, значения примерно в [-1, 1].
Field perlin(int period, Rng &rng) {
  std::vector<double> gx(period * period), gy(period * period);
  for (int i = 0; i < period * period; i++) {
    const double ang = rng.uniform() * 2.0 * kPi;
    gx[i] = std::cos(ang);
    gy[i] = std::sin(ang);
  }
  auto grad = [&](int ix, int iy, double dx, double dy) {
    const int idx = (((iy % period) + period) % period) * period +
                    (((ix % period) + period) % period);
    return gx[idx] * dx + gy[idx] * dy;
  };

  Field out(static_cast<size_t>(kSize) * kSize);
  for (int py = 0; py < kSize; py++) {
    for (int px = 0; px < kSize; px++) {
      const double x = static_cast<double>(px) / kSize * period;
      const double y = static_cast<double>(py) / kSize * period;
      const int x0 = static_cast<int>(std::floor(x));
      const int y0 = static_cast<int>(std::floor(y));
      const double fx = x - x0, fy = y - y0;
      const double n00 = grad(x0, y0, fx, fy);
      const double n10 = grad(x0 + 1, y0, fx - 1, fy);
      const double n01 = grad(x0, y0 + 1, fx, fy - 1);
      const double n11 = grad(x0 + 1, y0 + 1, fx - 1, fy - 1);
      const double u = fade(fx), v = fade(fy);
      const double nx0 = n00 + u * (n10 - n00);
      const double nx1 = n01 + u * (n11 - n01);
      out[static_cast<size_t>(py) * kSize + px] = (nx0 + v * (nx1 - nx0)) * 1.41;
    }
  }
  return out;
}

Field fbm(int basePeriod, int octaves, Rng &rng) {
  Field total(static_cast<size_t>(kSize) * kSize, 0.0);
  double amp = 1.0, norm = 0.0;
  for (int o = 0; o < octaves; o++) {
    const Field n = perlin(basePeriod << o, rng);
    for (size_t i = 0; i < total.size(); i++)
      total[i] += amp * n[i];
    norm += amp;
    amp *= 0.5;
  }
  for (double &v : total)
    v /= norm;
  return total;
}

size_t idx(int x, int y) { return static_cast<size_t>(y) * kSize + x; }

Vec3 mul(const Vec3 &a, double s) { return {a[0] * s, a[1] * s, a[2] * s}; }
Vec3 lerp3(const Vec3 &a, const Vec3 &b, double t) {
  return {a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t,
          a[2] + (b[2] - a[2]) * t};
}
Vec3 gray(double v) { return {v, v, v}; }

// ---------------------------------------------------------------------------
// Материалы
// ---------------------------------------------------------------------------
void makeBricks(Rng &rng) {
  const int rows = 8, bricksPerRow = 4, mortarWidth = 7;
  const int bh = kSize / rows, bw = kSize / bricksPerRow;
  const Field grain = fbm(8, 4, rng);
  Image albedo, spec;

  for (int y = 0; y < kSize; y++) {
    for (int x = 0; x < kSize; x++) {
      const int row = y / bh;
      const int shift = (row % 2) * (bw / 2);
      const int xs = (x + shift) % kSize;
      const int col = xs / bw;
      const bool mortar = (xs % bw < mortarWidth) || (y % bh < mortarWidth);
      const double g = grain[idx(x, y)];
      const int id = (row * 7 + col * 13) % 11;
      const double tint = 0.75 + 0.25 * (id / 10.0);

      if (mortar) {
        albedo.at(x, y) = mul({0.62, 0.60, 0.56}, 0.85 + 0.2 * g);
        spec.at(x, y) = gray(0.0);
      } else {
        albedo.at(x, y) = mul({0.62, 0.25, 0.18}, tint * (0.85 + 0.35 * g));
        spec.at(x, y) = gray(0.25 + 0.15 * (g * 0.5 + 0.5));
      }
    }
  }
  save("bricks", "albedo", albedo);
  save("bricks", "specular", spec);
}

void makeStone(Rng &rng) {
  const int n = 4, groutWidth = 6;
  const int t = kSize / n;
  const Field veins = fbm(4, 5, rng);
  Image albedo, spec;

  for (int y = 0; y < kSize; y++) {
    for (int x = 0; x < kSize; x++) {
      const bool grout = (x % t < groutWidth) || (y % t < groutWidth);
      const double v = veins[idx(x, y)];
      if (grout) {
        albedo.at(x, y) = {0.18, 0.18, 0.20};
        spec.at(x, y) = gray(0.0);
      } else {
        const int id = ((x / t) * 5 + (y / t) * 3) % 7;
        const double tint = 0.7 + 0.3 * id / 6.0;
        Vec3 c = mul({0.50, 0.52, 0.56}, tint * (0.9 + 0.3 * v));
        if (std::fabs(v) < 0.04)
          c = mul(c, 1.5);
        albedo.at(x, y) = c;
        spec.at(x, y) = gray(0.85 - 0.3 * (v * 0.5 + 0.5));
      }
    }
  }
  save("stone", "albedo", albedo);
  save("stone", "specular", spec);
}

void makeCrate(Rng &rng) {
  const int frame = 48;
  const int plankH = (kSize - 2 * frame) / 4;
  const Field grain = fbm(3, 3, rng);
  const Vec3 light = {0.72, 0.50, 0.26}, dark = {0.42, 0.27, 0.12};
  Image albedo, spec;

  for (int y = 0; y < kSize; y++) {
    for (int x = 0; x < kSize; x++) {
      const bool border = x < frame || x >= kSize - frame || y < frame ||
                          y >= kSize - frame;
      const int plank = y < frame ? 0 : std::min((y - frame) / plankH, 3);
      const bool seam = !border && ((y - frame) % plankH < 3);
      const double stripes =
          0.5 + 0.5 * std::sin(y * 0.35 + grain[idx(x, y)] * 40.0 + plank * 2.0);

      Vec3 wood = lerp3(dark, light, stripes);
      if (border)
        wood = mul(wood, 0.75);
      if (seam)
        wood = mul(wood, 0.35);
      albedo.at(x, y) = wood;
      spec.at(x, y) = gray(seam ? 0.0 : 0.18 + 0.12 * stripes);
    }
  }
  save("crate", "albedo", albedo);
  save("crate", "specular", spec);
}

// Магма: тёмная порода с трещинами. Маска трещин берётся из "хребтового" шума
// Перлина; emissive-текстура содержит только светящиеся трещины.
void makeMagma(Rng &rng) {
  const Field rock = fbm(4, 5, rng);
  const Field ridge = fbm(3, 4, rng);
  const Vec3 lava = {1.0, 0.38, 0.05};
  Image albedo, spec, emissive;

  for (int y = 0; y < kSize; y++) {
    for (int x = 0; x < kSize; x++) {
      const double ridged = 1.0 - std::fabs(ridge[idx(x, y)]) * 2.2;
      const double cracks =
          std::pow(std::clamp((ridged - 0.62) / 0.3, 0.0, 1.0), 1.5);
      const Vec3 rockCol =
          mul({0.12, 0.10, 0.10}, 0.7 + 0.8 * (rock[idx(x, y)] * 0.5 + 0.5));

      Vec3 a = lerp3(rockCol, mul(lava, 0.9), cracks);
      albedo.at(x, y) = a;
      emissive.at(x, y) = mul(lava, std::pow(cracks, 1.2) * 1.2);
      spec.at(x, y) = gray(0.5 * (1.0 - cracks));
    }
  }
  save("magma", "albedo", albedo);
  save("magma", "specular", spec);
  save("magma", "emissive", emissive);
}

// Шахматка без specular/emissive: для неё используются служебные чёрные текстуры.
void makeChecker() {
  const int t = kSize / 8;
  Image albedo;
  for (int y = 0; y < kSize; y++) {
    for (int x = 0; x < kSize; x++) {
      const double c = ((x / t + y / t) % 2) ? 1.0 : 0.0;
      albedo.at(x, y) = {0.15 + 0.75 * c, 0.2 + 0.7 * c, 0.9 - 0.7 * c};
    }
  }
  save("checker", "albedo", albedo);
}

} // namespace

int main(int argc, char **argv) {
  output_dir = argc > 1 ? argv[1] : DEFAULT_OUTPUT_DIR;
  std::error_code ec;
  std::filesystem::create_directories(output_dir, ec);
  if (ec) {
    std::cerr << "Не удалось создать каталог " << output_dir << ": " << ec.message()
              << '\n';
    return 1;
  }

  std::cout << "Генерация текстур в " << output_dir.string() << '\n';
  Rng rng(12345);
  makeBricks(rng);
  makeStone(rng);
  makeCrate(rng);
  makeMagma(rng);
  makeChecker();
  std::cout << "Готово.\n";
  return 0;
}
