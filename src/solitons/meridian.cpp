// Real, reflection-invariant SU(3) meridian action and left link derivatives.
// c++ -O3 -march=native -std=c++17 -shared -fPIC meridian.cpp -o meridian.so
#include <algorithm>
#include <array>
#include <cmath>
struct Matrix {
  double v[3][3]{};
};
static Matrix operator+(Matrix a, const Matrix &b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      a.v[i][j] += b.v[i][j];
  return a;
}
static Matrix operator-(Matrix a, const Matrix &b) {
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      a.v[i][j] -= b.v[i][j];
  return a;
}
static Matrix operator*(double x, Matrix a) {
  for (auto &row : a.v)
    for (double &t : row)
      t *= x;
  return a;
}
static Matrix operator*(const Matrix &a, const Matrix &b) {
  Matrix c;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      c.v[i][j] =
          a.v[i][0] * b.v[0][j] + a.v[i][1] * b.v[1][j] + a.v[i][2] * b.v[2][j];
  return c;
}
static double norm(const Matrix &a) {
  double s = 0;
  for (auto &row : a.v)
    for (double x : row)
      s += x * x;
  return s;
}
static double trace(const Matrix &a) {
  return a.v[0][0] + a.v[1][1] + a.v[2][2];
}
static Matrix transpose(const Matrix &a) {
  Matrix b;
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++)
      b.v[i][j] = a.v[j][i];
  return b;
}
static const Matrix one = []() {
  Matrix q;
  for (int i = 0; i < 3; i++)
    q.v[i][i] = 1.;
  return q;
}();
// Field arrays have components first: phi, Q, radial link, axial link.
// Coefficients are volumes for V, [Q,phi], four covariant hops, plaquette.
extern "C" void meridian_action(int nr, int nz, double lambda, double v2,
                                double zeta, double c3, const double *weight,
                                const Matrix *fields, Matrix *gradients,
                                double *energy) {
  const int N = nr * nz, stride[] = {nz, 1};
  std::fill(gradients, gradients + 4 * N, Matrix{});
  std::fill(energy, energy + 3, 0.);
  for (int k = 0; k < N; k++) {
    const Matrix &f = fields[k];
    const Matrix &h = fields[k + N];
    const double *w = weight + 7 * k;
    double diff = 2 * norm(f) - v2;
    energy[2] += .25 * lambda * w[0] * diff * diff;
    Matrix grad_v = (2 * lambda * w[0] * diff) * f;
    if (zeta != 0.) {
      Matrix f2 = f * f;
      double diff3 = trace(f * f2) - c3;
      energy[2] += .5 * zeta * w[0] * diff3 * diff3;
      grad_v = grad_v + (3. * zeta * w[0] * diff3) * f2;
    }
    Matrix c = h * f - f * h;
    energy[1] += w[1] * norm(c);
    gradients[k] = gradients[k] + grad_v + 2 * w[1] * (h * c - c * h);
    gradients[N + k] = gradients[N + k] + 2 * w[1] * (c * f - f * c);
    for (int a = 0; a < 2; a++) {
      if ((a == 0 && k / nz == nr - 1) || (a == 1 && k % nz == nz - 1))
        continue;
      const int j = k + stride[a], lk = (2 + a) * N + k;
      const Matrix &u = fields[lk];
      Matrix ut = transpose(u);
      for (int b = 0; b < 2; b++) {
        double coeff = w[2 + 2 * b + a];
        const int p = b * N + k, q = b * N + j;
        Matrix back = u * fields[q] * ut;
        Matrix d = fields[p] - back;
        energy[1 - b] += coeff * norm(d);
        Matrix g = (2 * coeff) * d;
        gradients[p] = gradients[p] + g;
        gradients[q] = gradients[q] - ut * g * u;
        gradients[lk] =
            gradients[lk] + 2 * coeff * (back * fields[p] - fields[p] * back);
      }
    }
    if (k / nz < nr - 1 && k % nz < nz - 1) {
      const int a = 2 * N + k, b = 3 * N + k + nz, c = 2 * N + k + 1,
                e = 3 * N + k;
      Matrix p =
          fields[a] * fields[b] * transpose(fields[c]) * transpose(fields[e]);
      energy[0] += w[6] * norm(one - p);
      Matrix g = w[6] * (p - transpose(p));
      gradients[a] = gradients[a] + g;
      gradients[b] = gradients[b] + transpose(fields[a]) * g * fields[a];
      gradients[c] = gradients[c] - transpose(fields[e]) * g * fields[e];
      gradients[e] = gradients[e] - g;
    }
  }
}
