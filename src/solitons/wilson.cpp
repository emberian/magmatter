// SU(3) Wilson plaquettes and adjoint hopping on an open orthogonal grid.
// Build: c++ -O3 -march=native -fopenmp -std=c++17 wilson.cpp -o wilson
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
using C = std::complex<double>;
struct Mat {
  C v[3][3]{};
};
Mat operator+(Mat a, const Mat &b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      a.v[i][j] += b.v[i][j];
  return a;
}
Mat operator-(Mat a, const Mat &b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      a.v[i][j] -= b.v[i][j];
  return a;
}
Mat operator*(double x, Mat a) {
  for (auto &row : a.v)
    for (C &t : row)
      t *= x;
  return a;
}
Mat operator*(const Mat &a, const Mat &b) {
  Mat c;
  for (int i = 0; i < 3; i++)
    for (int k = 0; k < 3; k++)
      for (int j = 0; j < 3; j++)
        c.v[i][j] += a.v[i][k] * b.v[k][j];
  return c;
}
Mat adj(const Mat &a) {
  Mat b;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      b.v[i][j] = conj(a.v[j][i]);
  return b;
}
double norm2(const Mat &a) {
  double s = 0;
  for (auto &row : a.v)
    for (C t : row)
      s += norm(t);
  return s;
}
double trace(const Mat &a) { return real(a.v[0][0] + a.v[1][1] + a.v[2][2]); }
Mat traceless(Mat a) {
  C t = (a.v[0][0] + a.v[1][1] + a.v[2][2]) / 3.;
  for (int i = 0; i < 3; i++)
    a.v[i][i] -= t;
  return a;
}
Mat project(const Mat &a) { return traceless(.5 * (a - adj(a))); }
Mat transport(const Mat &u, const Mat &x) { return u * x * adj(u); }
const Mat unit = []() {
  Mat a;
  for (int i = 0; i < 3; i++)
    a.v[i][i] = 1.;
  return a;
}();
Mat su3(Mat a) {
  // Project two columns to orthonormal vectors, reconstruct det-one third.
  double n = 0;
  for (int i = 0; i < 3; i++)
    n += norm(a.v[i][0]);
  for (int i = 0; i < 3; i++)
    a.v[i][0] /= sqrt(n);
  C dot = 0;
  for (int i = 0; i < 3; i++)
    dot += conj(a.v[i][0]) * a.v[i][1];
  n = 0;
  for (int i = 0; i < 3; i++) {
    a.v[i][1] -= dot * a.v[i][0];
    n += norm(a.v[i][1]);
  }
  for (int i = 0; i < 3; i++)
    a.v[i][1] /= sqrt(n);
  for (int i = 0; i < 3; i++) {
    int j = (i + 1) % 3, k = (i + 2) % 3;
    a.v[i][2] = conj(a.v[j][0] * a.v[k][1] - a.v[j][1] * a.v[k][0]);
  }
  return a;
}
struct Site {
  Mat field, link[3];
};
struct Geometry {
  int loc[3];
  double vol, hop[3], plaq[3][3];
  bool edge, fixlink[3];
};
template <class T> void read(std::ifstream &f, T *p, size_t n) {
  f.read(reinterpret_cast<char *>(p), sizeof(T) * n);
  if (!f)
    throw std::runtime_error("short input");
}
int main(int argc, char **argv) {
  if (argc != 5) {
    std::cerr << "wilson seed.bin steps log_interval output.bin\n";
    return 2;
  }
  std::ifstream input(argv[1], std::ios::binary);
  int n[3], pins[2];
  double lam, v2;
  read(input, n, 3);
  read(input, pins, 2);
  read(input, &lam, 1);
  read(input, &v2, 1);
  const int N = n[0] * n[1] * n[2], stride[] = {n[1] * n[2], n[2], 1};
  std::vector<double> dx[3], dual[3];
  for (int a = 0; a < 3; a++) {
    std::vector<double> axis(n[a]);
    read(input, axis.data(), axis.size());
    dx[a].resize(n[a]);
    dual[a].resize(n[a]);
    for (int j = 0; j < n[a] - 1; j++)
      dx[a][j] = axis[j + 1] - axis[j];
    for (int j = 0; j < n[a]; j++)
      dual[a][j] = .5 * (dx[a][j] + (j ? dx[a][j - 1] : 0.));
  }
  std::vector<Site> state(N), step(N), velocity(N), accepted(N);
  read(input, state.data(), N);
  std::vector<Geometry> geometry(N);
  for (int k = 0; k < N; k++) {
    auto &h = geometry[k];
    h.vol = 1;
    for (int a = 0; a < 3; a++) {
      h.loc[a] = (k / stride[a]) % n[a];
      h.vol *= dual[a][h.loc[a]];
      h.edge |= h.loc[a] == 0 || h.loc[a] == n[a] - 1;
    }
    for (int a = 0; a < 3; a++) {
      int i = h.loc[a];
      h.hop[a] = dx[a][i] ? h.vol / (dual[a][i] * dx[a][i]) : 0.;
      for (int b = 0; b < 3; b++)
        if (a != b) {
          h.fixlink[a] |= h.loc[b] == 0 || h.loc[b] == n[b] - 1;
          h.plaq[a][b] = (dx[a][i] && dx[b][h.loc[b]])
                             ? dual[3 - a - b][h.loc[3 - a - b]] /
                                   (dx[a][i] * dx[b][h.loc[b]])
                             : 0.;
        }
    }
  }
  const int iters = std::atoi(argv[2]), period = std::atoi(argv[3]);
  double dt = .42, mixing = .1;
  int positive = 0;
  double accepted_energy = std::numeric_limits<double>::infinity();
  int rejected = 0;
  std::cout << std::setprecision(12);
  for (int it = 0; it <= iters; it++) {
    double ym = 0, kin = 0, pot = 0, power = 0, vnorm = 0, fnorm = 0,
           maxforce = 0;
#pragma omp parallel for reduction(+ : ym, kin, pot, power, vnorm, fnorm)      \
    reduction(max : maxforce) schedule(static)
    for (int k = 0; k < N; k++) {
      const auto &h = geometry[k];
      const auto &p = state[k];
      double mismatch = 2 * norm2(p.field) - v2;
      pot += h.vol * lam * .25 * mismatch * mismatch;
      Mat grad = (2 * h.vol * lam * mismatch) * p.field;
      double hess = h.vol * lam * (2 * std::abs(mismatch) + 8 * norm2(p.field));
      for (int a = 0; a < 3; a++) {
        int next = k + stride[a], prev = k - stride[a];
        if (h.loc[a] > 0) {
          const auto &q = state[prev];
          double w = geometry[prev].hop[a];
          grad =
              grad + (2 * w) * (p.field - transport(adj(q.link[a]), q.field));
          hess += 2 * w;
        }
        if (!h.hop[a])
          continue;
        const Mat &u = p.link[a];
        const Mat phi = transport(u, state[next].field);
        grad = grad + (2 * h.hop[a]) * (p.field - phi);
        hess += 2 * h.hop[a];
        kin += h.hop[a] * norm2(p.field - phi);
        // Left variations dU=XU; gradient inner product Re Tr(g^dag X).
        Mat staple;
        double diag = 0;
        for (int b = 0; b < 3; b++)
          if (a != b) {
            if (h.loc[b] < n[b] - 1) {
              Mat loop = u * state[next].link[b] *
                         adj(state[k + stride[b]].link[a]) * adj(p.link[b]);
              double w = h.plaq[a][b];
              staple = staple + w * loop;
              diag += w;
              if (a < b)
                ym += w * norm2(unit - loop);
            }
            if (h.loc[b] > 0) {
              int t = k - stride[b];
              Mat loop = u * adj(state[t + stride[a]].link[b]) *
                         adj(state[t].link[a]) * state[t].link[b];
              double w = geometry[t].plaq[a][b];
              staple = staple + w * loop;
              diag += w;
            }
          }
        if (!h.fixlink[a]) {
          Mat g = 2 * project(staple) +
                  (2 * h.hop[a]) * (phi * p.field - p.field * phi);
          step[k].link[a] =
              (-1. / (2 * diag + 4 * h.hop[a] * norm2(p.field) + 1.e-30)) * g;
        }
      }
      if (!h.edge) {
        Mat f = (-1. / hess) * traceless(.5 * (grad + adj(grad)));
        if (k == pins[0] || k == pins[1]) {
          // At double eigenvalue, tangent = variation of singleton eigenvalue
          // and SU(3) orbit. Project the proposed phi step in its current
          // frame.
          double scale = trace(p.field * p.field * p.field) / norm2(p.field);
          if (std::abs(scale) > 1.e-10) {
            Mat single = (1. / (3 * scale)) * (p.field + scale * unit);
            Mat pair = unit - single;
            Mat block = pair * f * pair;
            f = f - block + (.5 * trace(block)) * pair;
          }
        }
        step[k].field = f;
      }
      for (int a = -1; a < 3; a++) {
        const Mat &f = a < 0 ? step[k].field : step[k].link[a];
        Mat &v = a < 0 ? velocity[k].field : velocity[k].link[a];
        v = v + dt * f;
        fnorm += norm2(f);
        vnorm += norm2(v);
        for (int i = 0; i < 3; i++)
          for (int j = 0; j < 3; j++)
            power += real(conj(v.v[i][j]) * f.v[i][j]);
        maxforce = std::max(maxforce, sqrt(norm2(f)));
      }
    }
    const double energy = ym + kin + pot;
    if (!std::isfinite(energy) ||
        energy > accepted_energy + 1.e-12 * std::max(1., accepted_energy)) {
      state = accepted;
      std::fill(velocity.begin(), velocity.end(), Site{});
      dt = std::min(.42, dt * .58);
      mixing = .1;
      positive = 0;
      if (++rejected > 35)
        throw std::runtime_error("line search failed");
      --it;
      continue;
    }
    rejected = 0;
    accepted_energy = energy;
    if (it % period == 0 || it == iters)
      std::cout << it << " " << ym << " " << kin << " " << pot << " "
                << maxforce << "\n"
                << std::flush;
    if (it == iters || maxforce < 3e-8)
      break;
    accepted = state;
    if (power > 0) {
      if (++positive > 5) {
        dt = std::min(1.04 * dt, .72);
        mixing *= .99;
      }
    } else {
      dt *= .5;
      positive = 0;
      mixing = .1;
    }
    const double ratio = std::sqrt(vnorm / std::max(fnorm, 1.e-45));
#pragma omp parallel for schedule(static)
    for (int k = 0; k < N; k++) {
      for (int a = -1; a < 3; a++) {
        Mat &v = a < 0 ? velocity[k].field : velocity[k].link[a];
        const Mat &f = a < 0 ? step[k].field : step[k].link[a];
        v = power > 0 ? (1 - mixing) * v + (mixing * ratio) * f : Mat{};
        if (a < 0) {
          Mat &phi = state[k].field;
          if (k == pins[0] || k == pins[1]) {
            // Retraction to a degenerate orbit by a conjugation and change in
            // scale.
            double gap =
                3 * trace(phi * phi * phi) / std::max(norm2(phi), 1.e-40);
            if (std::abs(gap) > 1.e-9) {
              Mat rot = (dt / (gap * gap)) * (v * phi - phi * v);
              Mat u = su3(unit + rot + .5 * (rot * rot));
              double stretch = 1 + dt * trace(phi * v) / norm2(phi);
              phi = stretch * transport(u, phi);
            }
          } else
            phi = phi + dt * v;
        } else if (!geometry[k].fixlink[a] && geometry[k].hop[a]) {
          Mat x = dt * v;
          state[k].link[a] = su3((unit + x + .5 * (x * x)) * state[k].link[a]);
        }
      }
    }
  }
  std::ofstream output(argv[4], std::ios::binary);
  output.write(reinterpret_cast<const char *>(state.data()), sizeof(Site) * N);
  return output ? 0 : 3;
}
