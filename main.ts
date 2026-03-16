import "./style.css";
// import { SelectionManager } from "./ui-utils.js";
// import { EvaluationManager } from "./evaluation-manager.js";

export interface Point {
  x: number;
  y: number;
}

export interface DetectedShape {
  type: "circle" | "triangle" | "rectangle" | "pentagon" | "star";
  confidence: number;
  boundingBox: {
    x: number;
    y: number;
    width: number;
    height: number;
  };
  center: Point;
  area: number;
}

export interface DetectionResult {
  shapes: DetectedShape[];
  processingTime: number;
  imageWidth: number;
  imageHeight: number;
}

export class ShapeDetector {
  private canvas: HTMLCanvasElement;
  private ctx: CanvasRenderingContext2D;

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d")!;
  }

  /**
   * MAIN ALGORITHM IMPLEMENTATION
   * Detects shapes from scratch using Connected Component Labeling,
   * Moore Neighborhood Tracing, and Ramer-Douglas-Peucker approximation.
   */
  async detectShapes(imageData: ImageData): Promise<DetectionResult> {
    const startTime = performance.now();
    const shapes: DetectedShape[] = [];
    const width = imageData.width;
    const height = imageData.height;
    const data = imageData.data;

    // 1. Identify Background Color
    // Sample top-left corner as the background reference.
    const bgR = data[0], bgG = data[1], bgB = data[2];
    const isBg = (r: number, g: number, b: number, a: number) => {
      if (a < 128) return true; // Treat transparent as background
      return Math.abs(r - bgR) + Math.abs(g - bgG) + Math.abs(b - bgB) < 30; // Threshold tolerance
    };

    // 2. Create Foreground Mask (Thresholding)
    const mask = new Uint8Array(width * height);
    for (let i = 0; i < width * height; i++) {
      const idx = i * 4;
      if (!isBg(data[idx], data[idx + 1], data[idx + 2], data[idx + 3])) {
        mask[i] = 1; // 1 means foreground
      }
    }

    const visited = new Uint8Array(width * height);
    const components = [];

    // 3. Connected Component Labeling using BFS
    for (let y = 0; y < height; y++) {
      for (let x = 0; x < width; x++) {
        const i = y * width + x;
        if (mask[i] && !visited[i]) {
          const compPts: number[] = [];
          const q: Point[] = [{ x, y }];
          visited[i] = 1;

          let minX = x, maxX = x, minY = y, maxY = y;
          let sumX = 0, sumY = 0;
          let head = 0;

          while (head < q.length) {
            const p = q[head++];
            compPts.push(p.y * width + p.x);

            if (p.x < minX) minX = p.x;
            if (p.x > maxX) maxX = p.x;
            if (p.y < minY) minY = p.y;
            if (p.y > maxY) maxY = p.y;
            sumX += p.x;
            sumY += p.y;

            // Check 4-way neighbors
            const dirs = [[1, 0], [-1, 0], [0, 1], [0, -1]];
            for (const d of dirs) {
              const nx = p.x + d[0], ny = p.y + d[1];
              if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                const ni = ny * width + nx;
                if (mask[ni] && !visited[ni]) {
                  visited[ni] = 1;
                  q.push({ x: nx, y: ny });
                }
              }
            }
          }

          // Filter out tiny noise artifacts
          if (compPts.length > 50) {
            components.push({
              area: compPts.length,
              pts: compPts,
              minX, maxX, minY, maxY,
              sumX, sumY,
              startX: x, startY: y // The first pixel of a component is inherently on the top-left boundary
            });
          }
        }
      }
    }

    // 4. Shape Classification
    for (const comp of components) {
      const center = { x: comp.sumX / comp.area, y: comp.sumY / comp.area };
      const boundingBox = {
        x: comp.minX, y: comp.minY,
        width: comp.maxX - comp.minX + 1, height: comp.maxY - comp.minY + 1
      };

      const compSet = new Set<number>(comp.pts);
      // Trace the perimeter points sequentially
      const contour = this.traceContour(comp.startX, comp.startY, compSet, width, height);

      // If the contour trace failed or is too small, skip
      if (contour.length < 5) continue;

      // Extract Convex Hull and determine Shape Solidity
      const hull = this.getConvexHull(contour);
      const hullArea = this.polygonArea(hull);
      const solidity = comp.area / (hullArea || 1);
      
      // Calculate compactness constraint P^2 / A
      const compactness = (contour.length * contour.length) / comp.area;

      // Douglas-Peucker Polygon Vertex Approximation
      const diag = Math.sqrt(boundingBox.width ** 2 + boundingBox.height ** 2);
      const eps = Math.max(2, diag * 0.04); // dynamically adjust tolerance by component size
      
      let vertices = this.getVertices(contour, eps);
      vertices = this.refineVertices(vertices, 0.35); // Remove collinear lines ~20 degrees tolerance

      let shapeType: DetectedShape["type"] = "circle";
      let confidence = 0.8;

      // Detect Star: low solidity due to inward concavities
      if (solidity < 0.85) {
        shapeType = "star";
        confidence = Math.min(0.95, 1.0 - Math.abs(solidity - 0.5));
      } else {
        const vCount = vertices.length;
        
        // Match vertex amounts against classic shapes
        if (vCount === 3) {
          shapeType = "triangle";
          confidence = solidity > 0.9 ? 0.95 : 0.85;
        } else if (vCount === 4) {
          shapeType = "rectangle";
          confidence = 0.9;
        } else if (vCount === 5) {
          shapeType = "pentagon";
          confidence = 0.85;
        } else if (vCount === 6 && compactness < 15) {
          // Occasionally 6 vertices arise; decipher via compactness
          shapeType = compactness > 14 ? "pentagon" : "circle";
          confidence = 0.7;
        } else {
          // Rounded shape or unquantifiable multifaceted polygon
          shapeType = "circle";
          confidence = Math.min(1.0, 15 / compactness);
        }
        
        // Exception handler for ragged boundaries that shouldn't be circles
        if (shapeType === "circle" && compactness > 20) {
          if (vCount < 8) shapeType = "pentagon";
        }
      }

      shapes.push({
        type: shapeType,
        confidence: Number(confidence.toFixed(2)),
        boundingBox,
        center,
        area: comp.area
      });
    }

    const processingTime = performance.now() - startTime;
    return {
      shapes,
      processingTime,
      imageWidth: width,
      imageHeight: height,
    };
  }

  /**
   * Boundary tracing algorithm (Moore Neighborhood approach)
   * Traces the external pixels around a 2D component
   */
  private traceContour(startX: number, startY: number, compSet: Set<number>, width: number, height: number): Point[] {
    const contour: Point[] = [];
    // Ordered 8-directions clockwise
    const DIRS = [
      { dx: 0, dy: -1 }, { dx: 1, dy: -1 }, { dx: 1, dy: 0 }, { dx: 1, dy: 1 },
      { dx: 0, dy: 1 }, { dx: -1, dy: 1 }, { dx: -1, dy: 0 }, { dx: -1, dy: -1 }
    ];
    let currX = startX, currY = startY;
    let currDir = 0; // Starts pointing North
    const maxIters = compSet.size * 3;
    let iters = 0;

    start_traverse: while (iters < maxIters) {
      contour.push({ x: currX, y: currY });
      if (contour.length === 1 && compSet.size === 1) break;

      let found = false;
      // Begin searching from trailing left to identify exact next edge point
      let checkDir = (currDir + 6) % 8;
      for (let i = 0; i < 8; i++) {
        const dir = DIRS[checkDir];
        const nx = currX + dir.dx, ny = currY + dir.dy;
        if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
          if (compSet.has(ny * width + nx)) {
            currX = nx; currY = ny;
            currDir = checkDir;
            found = true;
            break;
          }
        }
        checkDir = (checkDir + 1) % 8;
      }

      // Exit early if we circle back to start, or end up floating (noise)
      if (!found || (currX === startX && currY === startY)) break;
      iters++;
    }
    return contour;
  }

  /**
   * Ramer-Douglas-Peucker approximation core
   */
  private rdp(points: Point[], epsilon: number): Point[] {
    if (points.length < 3) return points;
    let dmax = 0, index = 0;
    const end = points.length - 1;
    const p1 = points[0], p2 = points[end];

    const A = p2.y - p1.y, B = p1.x - p2.x, C = p2.x * p1.y - p1.x * p2.y;
    const den = Math.sqrt(A * A + B * B);

    for (let i = 1; i < end; i++) {
      const p = points[i];
      let d = 0;
      if (den === 0) {
        d = Math.sqrt((p.x - p1.x) ** 2 + (p.y - p1.y) ** 2);
      } else {
        d = Math.abs(A * p.x + B * p.y + C) / den;
      }
      if (d > dmax) { index = i; dmax = d; }
    }

    if (dmax > epsilon) {
      const left = this.rdp(points.slice(0, index + 1), epsilon);
      const right = this.rdp(points.slice(index), epsilon);
      // Combine whilst avoiding duplicate endpoint intersections
      return left.slice(0, left.length - 1).concat(right);
    } else {
      return [p1, p2];
    }
  }

  /**
   * Initiates RDP approximation across the whole enclosed contour
   */
  private getVertices(contour: Point[], epsilon: number): Point[] {
    if (contour.length < 5) return contour;
    let maxDist = 0;
    let p1 = 0, p2 = Math.floor(contour.length / 2);
    
    // Quick search for diametric points to split contour symmetrically
    for (let i = 0; i < contour.length; i++) {
      const d = (contour[i].x - contour[0].x) ** 2 + (contour[i].y - contour[0].y) ** 2;
      if (d > maxDist) { maxDist = d; p1 = i; }
    }
    maxDist = 0;
    for (let i = 0; i < contour.length; i++) {
      const d = (contour[i].x - contour[p1].x) ** 2 + (contour[i].y - contour[p1].y) ** 2;
      if (d > maxDist) { maxDist = d; p2 = i; }
    }

    if (p1 > p2) { const temp = p1; p1 = p2; p2 = temp; }
    const half1 = contour.slice(p1, p2 + 1);
    const half2 = contour.slice(p2).concat(contour.slice(0, p1 + 1));
    const v1 = this.rdp(half1, epsilon);
    const v2 = this.rdp(half2, epsilon);
    return v1.slice(0, -1).concat(v2.slice(0, -1));
  }

  /**
   * Refines output vertices from RDP by wiping collinear midsections
   */
  private refineVertices(verts: Point[], angleThresh: number): Point[] {
    if (verts.length <= 3) return verts;
    const res: Point[] = [];
    for (let i = 0; i < verts.length; i++) {
      const prev = verts[(i - 1 + verts.length) % verts.length];
      const curr = verts[i];
      const next = verts[(i + 1) % verts.length];

      const dx1 = curr.x - prev.x, dy1 = curr.y - prev.y;
      const dx2 = next.x - curr.x, dy2 = next.y - curr.y;

      const dot = dx1 * dx2 + dy1 * dy2;
      const cross = dx1 * dy2 - dy1 * dx2;
      const angle = Math.abs(Math.atan2(cross, dot));

      if (angle > angleThresh) res.push(curr);
    }
    return res.length > 0 ? res : verts;
  }

  /**
   * Monotone Chain Convex Hull Builder
   */
  private getConvexHull(points: Point[]): Point[] {
    if (points.length <= 3) return points;
    const pts = points.slice().sort((a, b) => a.x === b.x ? a.y - b.y : a.x - b.x);
    const cross = (o: Point, a: Point, b: Point) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
    const lower: Point[] = [], upper: Point[] = [];

    for (const p of pts) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    for (let i = pts.length - 1; i >= 0; i--) {
      const p = pts[i];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    upper.pop(); lower.pop();
    return lower.concat(upper);
  }

  /**
   * Calculates the exact area of any generic set of polygon coordinates
   */
  private polygonArea(points: Point[]): number {
    let area = 0;
    for (let i = 0; i < points.length; i++) {
      const j = (i + 1) % points.length;
      area += points[i].x * points[j].y - points[j].x * points[i].y;
    }
    return Math.abs(area / 2);
  }

  // Framework logic...
  loadImage(file: File): Promise<ImageData> {
    return new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => {
        this.canvas.width = img.width;
        this.canvas.height = img.height;
        this.ctx.drawImage(img, 0, 0);
        const imageData = this.ctx.getImageData(0, 0, img.width, img.height);
        resolve(imageData);
      };
      img.onerror = reject;
      img.src = URL.createObjectURL(file);
    });
  }
}
