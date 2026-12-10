// Camera projection in the browser (same model as courtsense/camera.py: pinhole + k1,k2 radial).
export function rodrigues(r) {
  const th = Math.hypot(r[0], r[1], r[2]);
  if (th < 1e-12) return [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const [x, y, z] = r.map((v) => v / th), c = Math.cos(th), s = Math.sin(th), C = 1 - c;
  return [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
          [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
          [z * x * C - y * s, z * y * C + x * s, c + z * z * C]];
}
export function makeCamera(d) {
  const R = rodrigues(d.rvec), t = d.tvec, K = d.K, k1 = d.dist[0], k2 = d.dist[1];
  return {
    width: d.width, height: d.height, center: d.center,
    project([X, Y, Z]) {
      const xc = R[0][0] * X + R[0][1] * Y + R[0][2] * Z + t[0];
      const yc = R[1][0] * X + R[1][1] * Y + R[1][2] * Z + t[1];
      const zc = R[2][0] * X + R[2][1] * Y + R[2][2] * Z + t[2];
      if (zc <= 1e-6) return null;
      const xn = xc / zc, yn = yc / zc, r2 = xn * xn + yn * yn, f = 1 + k1 * r2 + k2 * r2 * r2;
      return [K[0][0] * xn * f + K[0][2], K[1][1] * yn * f + K[1][2]];
    },
  };
}
