// Converts 21 MediaPipe hand landmarks into the 63-number model input.
// MUST match the Python normalize() used for training (see 02_INTERFACE_CONTRACT.md).
//   landmarks: array of 21 {x, y, z} in normalized image coordinates (0..1)
//   isLeft:    true if MediaPipe's handedness label is "Left"
//   width, height: size of the image the landmarks came from (video.videoWidth / videoHeight)
export function normalize(landmarks, isLeft, width, height) {
  // 1. pixel units, so the image aspect ratio doesn't squash the hand
  const pts = landmarks.map((p) => [p.x * width, p.y * height, p.z * width]);
  // 2. mirror left hands into right hands
  if (isLeft) for (const p of pts) p[0] = -p[0];
  // 3. move the wrist (point 0) to the origin
  const [wx, wy, wz] = pts[0];
  const rel = pts.map(([x, y, z]) => [x - wx, y - wy, z - wz]);
  // 4. scale by the largest 2D distance from the wrist
  let scale = 0;
  for (const [x, y] of rel) scale = Math.max(scale, Math.hypot(x, y));
  if (scale === 0) scale = 1;
  // 5. flatten to [x0, y0, z0, x1, y1, z1, ...]
  const out = new Float32Array(63);
  rel.forEach(([x, y, z], i) => {
    out[i * 3] = x / scale;
    out[i * 3 + 1] = y / scale;
    out[i * 3 + 2] = z / scale;
  });
  return out;
}
