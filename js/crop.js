// Hand crop for the MobileNetV2 model. MUST match Taieba's training crop
// (verified against her 16 samples: max difference < 1e-6).
//   1. bounding box of the 21 landmarks, in pixels
//   2. square side = 1.5 x the larger side of that box, centered on the box center
//   3. returned as [y1, x1, y2, x2] normalized to 0..1 (the tf.image.cropAndResize format).
//      The box may extend past the image; the outside area is filled with 0 (black).
// The crop is then resized to 128x128 (bilinear) from the RGB, unmirrored frame.
export function computeCropBox(landmarks, width, height, pad = 1.5) {
  let minX = Infinity, minY = Infinity, maxX = -Infinity, maxY = -Infinity;
  for (const p of landmarks) {
    const x = p.x * width;
    const y = p.y * height;
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  let side = pad * Math.max(maxX - minX, maxY - minY);
  if (side === 0) side = 1;
  return [
    (cy - side / 2) / height,
    (cx - side / 2) / width,
    (cy + side / 2) / height,
    (cx + side / 2) / width,
  ];
}
