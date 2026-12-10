import { useEffect, useMemo, useRef, useState, type DragEvent } from "react";
import {
  AlertTriangle,
  Check,
  Code2,
  Copy,
  Download,
  ExternalLink,
  ImageIcon,
  Layers,
  Loader2,
  RotateCcw,
  ScanSearch,
  Sparkles,
  Upload,
  ZoomIn,
  ZoomOut,
} from "lucide-react";
import { TransformComponent, TransformWrapper } from "react-zoom-pan-pinch";
import { Toaster, toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Separator } from "@/components/ui/separator";
import { Slider } from "@/components/ui/slider";
import { Switch } from "@/components/ui/switch";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";

interface Detection {
  defect_type: string;
  confidence: number;
  bbox_xyxy: [number, number, number, number];
}

interface PredictionResponse {
  filename: string;
  image_size: { width: number; height: number };
  is_steel_surface?: boolean;
  warning?: string | null;
  num_defects: number;
  latency_ms: number;
  detections: Detection[];
}

interface SampleImage {
  label: string;
  defectClass: string;
  filename: string;
  path: string;
}

interface PlacedRect {
  x: number;
  y: number;
  w: number;
  h: number;
}

const API_URL =
  import.meta.env.VITE_API_URL ||
  "https://zakeer1408--defect-detection-cv-defectdetector-api.us-east.modal.run";

const API_FLOOR_THRESHOLD = 0.15;

const DEFECT_COLORS: Record<string, string> = {
  crazing: "#d97706",
  inclusion: "#dc2626",
  patches: "#059669",
  pitted_surface: "#7c3aed",
  "rolled-in_scale": "#0891b2",
  scratches: "#ea580c",
};

const SAMPLES: SampleImage[] = [
  {
    label: "Scratches",
    defectClass: "scratches",
    filename: "scratches_241.jpg",
    path: "/samples/scratches_241.jpg",
  },
  {
    label: "Crazing",
    defectClass: "crazing",
    filename: "crazing_244.jpg",
    path: "/samples/crazing_244.jpg",
  },
  {
    label: "Inclusion",
    defectClass: "inclusion",
    filename: "inclusion_245.jpg",
    path: "/samples/inclusion_245.jpg",
  },
  {
    label: "Patches",
    defectClass: "patches",
    filename: "patches_246.jpg",
    path: "/samples/patches_246.jpg",
  },
  {
    label: "Pitted Surface",
    defectClass: "pitted_surface",
    filename: "pitted_surface_245.jpg",
    path: "/samples/pitted_surface_245.jpg",
  },
  {
    label: "Rolled-in Scale",
    defectClass: "rolled-in_scale",
    filename: "rolled-in_scale_241.jpg",
    path: "/samples/rolled-in_scale_241.jpg",
  },
];

function getColor(defectType: string): string {
  return DEFECT_COLORS[defectType] || "#141413";
}

function formatLabel(defectType: string): string {
  return defectType.replace(/_/g, " ").replace(/-/g, " ");
}

function rectsOverlap(a: PlacedRect, b: PlacedRect, pad: number): boolean {
  return (
    a.x < b.x + b.w + pad &&
    a.x + a.w + pad > b.x &&
    a.y < b.y + b.h + pad &&
    a.y + a.h + pad > b.y
  );
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [activeSample, setActiveSample] = useState<string | null>(null);
  const [threshold, setThreshold] = useState<number>(0.35);
  const [showBoxes, setShowBoxes] = useState<boolean>(true);
  const [showLabels, setShowLabels] = useState<boolean>(true);
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);
  const [selectedClassFilter, setSelectedClassFilter] = useState<string | null>(
    null
  );
  const [activeTab, setActiveTab] = useState<string>("inspector");
  const [isDragging, setIsDragging] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(false);
  const [copiedJson, setCopiedJson] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<PredictionResponse | null>(null);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    return () => {
      if (previewUrl && previewUrl.startsWith("blob:")) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const isRejectedNonSteel = result?.is_steel_surface === false;

  // Filter fetched detections live against the current slider threshold
  const thresholdedDetections = useMemo(() => {
    if (!result) return [];
    return result.detections
      .map((det, originalIdx) => ({ det, originalIdx }))
      .filter(({ det }) => det.confidence >= threshold);
  }, [result, threshold]);

  const detectedClasses = useMemo(() => {
    const counts = new Map<string, number>();
    thresholdedDetections.forEach(({ det }) => {
      counts.set(det.defect_type, (counts.get(det.defect_type) || 0) + 1);
    });
    return Array.from(counts.entries());
  }, [thresholdedDetections]);

  const activeClassFilter = useMemo(() => {
    if (!selectedClassFilter) return null;
    return detectedClasses.some(([cls]) => cls === selectedClassFilter)
      ? selectedClassFilter
      : null;
  }, [selectedClassFilter, detectedClasses]);

  const visibleDetections = useMemo(() => {
    if (!activeClassFilter) return thresholdedDetections;
    return thresholdedDetections.filter(
      ({ det }) => det.defect_type === activeClassFilter
    );
  }, [thresholdedDetections, activeClassFilter]);

  const filteredResult = useMemo<PredictionResponse | null>(() => {
    if (!result) return null;
    return {
      ...result,
      num_defects: thresholdedDetections.length,
      detections: thresholdedDetections.map(({ det }) => det),
    };
  }, [result, thresholdedDetections]);

  const hiddenBelowThresholdCount = result
    ? result.detections.length - thresholdedDetections.length
    : 0;

  // Draw image, bounding boxes, and resolution-scaled labels on canvas
  useEffect(() => {
    if (activeTab !== "inspector" || !previewUrl || !canvasRef.current) return;
    const canvas = canvasRef.current;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const img = new Image();
    img.onload = () => {
      const scale = img.width < 400 ? 2.5 : 1;
      canvas.width = Math.round(img.width * scale);
      canvas.height = Math.round(img.height * scale);

      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);

      if (!result || !showBoxes) return;

      // Scale stroke & text proportionally so labels stay crisp on large uploads
      const uiScale = Math.max(1, Math.max(canvas.width, canvas.height) / 500);

      // Pass 1: Bounding boxes
      visibleDetections.forEach(({ det, originalIdx }) => {
        const [x1, y1, x2, y2] = det.bbox_xyxy.map((v) => v * scale);
        const color = getColor(det.defect_type);
        const isHovered = hoveredIdx === originalIdx;
        const isDimmed = hoveredIdx !== null && !isHovered;

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.22 : 1;

        if (isHovered) {
          ctx.fillStyle = `${color}28`;
          ctx.fillRect(x1, y1, x2 - x1, y2 - y1);
        }

        ctx.strokeStyle = color;
        ctx.lineWidth = (isHovered ? 4 : 2.5) * uiScale;
        ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
        ctx.restore();
      });

      // Pass 2: Labels with automatic collision offset
      const placedLabels: PlacedRect[] = [];
      const fontSize = Math.round(12 * uiScale);
      const labelH = Math.round(22 * uiScale);
      const padX = Math.round(7 * uiScale);
      const margin = Math.round(4 * uiScale);
      ctx.font = `600 ${fontSize}px Inter, system-ui, sans-serif`;

      visibleDetections.forEach(({ det, originalIdx }) => {
        const isHovered = hoveredIdx === originalIdx;
        const isDimmed = hoveredIdx !== null && !isHovered;
        if (!showLabels && !isHovered) return;

        const [x1, y1] = det.bbox_xyxy.map((v) => v * scale);
        const color = getColor(det.defect_type);
        const label = `${formatLabel(det.defect_type)} ${(
          det.confidence * 100
        ).toFixed(1)}%`;

        const labelW = ctx.measureText(label).width + padX * 2;
        const labelX = Math.max(
          margin,
          Math.min(x1, canvas.width - labelW - margin)
        );
        let labelY =
          y1 > labelH + margin * 1.5 ? y1 - labelH - margin / 2 : y1 + margin;

        let candidate: PlacedRect = {
          x: labelX,
          y: labelY,
          w: labelW,
          h: labelH,
        };
        let guard = 0;
        while (
          placedLabels.some((r) => rectsOverlap(candidate, r, margin)) &&
          guard < 8
        ) {
          labelY += labelH + margin;
          if (labelY + labelH > canvas.height - margin) {
            labelY = margin;
            break;
          }
          candidate = { x: labelX, y: labelY, w: labelW, h: labelH };
          guard += 1;
        }
        placedLabels.push(candidate);

        ctx.save();
        ctx.globalAlpha = isDimmed ? 0.25 : 1;
        ctx.fillStyle = color;
        ctx.fillRect(candidate.x, candidate.y, candidate.w, candidate.h);

        ctx.fillStyle = "#ffffff";
        ctx.fillText(
          label,
          candidate.x + padX,
          candidate.y + Math.round(15 * uiScale)
        );
        ctx.restore();
      });
    };
    img.src = previewUrl;
  }, [
    activeTab,
    previewUrl,
    result,
    showBoxes,
    showLabels,
    hoveredIdx,
    visibleDetections,
  ]);

  const runInspection = async (
    fileToInspect: File,
    activeThreshold: number,
    force = false
  ) => {
    setLoading(true);
    setError(null);
    setHoveredIdx(null);
    setSelectedClassFilter(null);

    try {
      const formData = new FormData();
      formData.append("file", fileToInspect);

      const url = `${API_URL}/predict?threshold=${API_FLOOR_THRESHOLD.toFixed(
        2
      )}${force ? "&force=true" : ""}`;

      const response = await fetch(url, {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`API error (${response.status})`);
      }

      const data: PredictionResponse = await response.json();
      setResult(data);

      if (data.is_steel_surface === false) {
        toast.warning("Non-steel image detected — inspection skipped.");
      } else {
        const visibleCount = data.detections.filter(
          (d) => d.confidence >= activeThreshold
        ).length;
        toast.success(
          `Found ${visibleCount} defect${visibleCount === 1 ? "" : "s"} (≥${Math.round(
            activeThreshold * 100
          )}%) in ${Math.round(data.latency_ms)} ms`
        );
      }
    } catch (err) {
      const message =
        err instanceof Error ? err.message : "Failed to run inspection.";
      setError(message);
      toast.error(message);
    } finally {
      setLoading(false);
    }
  };

  const handleFileSelect = (file: File | null) => {
    if (!file) return;
    if (!file.type.startsWith("image/")) {
      toast.error("Please select a valid image file (.jpg, .png, .webp).");
      return;
    }
    setActiveSample(null);
    setSelectedFile(file);
    setResult(null);
    setError(null);
    setSelectedClassFilter(null);
    setPreviewUrl(URL.createObjectURL(file));
  };

  const handleSampleClick = async (sample: SampleImage) => {
    try {
      setActiveSample(sample.filename);
      setError(null);
      const res = await fetch(sample.path);
      if (!res.ok) throw new Error(`Could not load sample ${sample.filename}`);
      const blob = await res.blob();
      const file = new File([blob], sample.filename, {
        type: blob.type || "image/jpeg",
      });
      setSelectedFile(file);
      setPreviewUrl(sample.path);
      await runInspection(file, threshold);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Failed to load sample image.";
      setError(msg);
      toast.error(msg);
    }
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0] || null;
    handleFileSelect(file);
  };

  const handleDownloadCanvas = () => {
    if (!canvasRef.current) return;
    const link = document.createElement("a");
    const baseName = selectedFile?.name.replace(/\.[^.]+$/, "") || "inspection";
    link.download = `${baseName}_annotated.png`;
    link.href = canvasRef.current.toDataURL("image/png");
    link.click();
    toast.success("Annotated image downloaded.");
  };

  const handleCopyJson = async () => {
    if (!filteredResult) return;
    await navigator.clipboard.writeText(JSON.stringify(filteredResult, null, 2));
    setCopiedJson(true);
    toast.success("JSON response copied to clipboard.");
    setTimeout(() => setCopiedJson(false), 1800);
  };

  return (
    <div className="min-h-screen bg-[#F6F4EE] text-[#141413]">
      <Toaster theme="light" position="bottom-right" />

      {/* Top Navigation Bar */}
      <header className="sticky top-0 z-20 border-b border-[#E5E1D8] bg-[#F6F4EE]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-lg bg-[#141413] text-[#F6F4EE]">
              <ScanSearch className="h-5 w-5" />
            </div>
            <div>
              <h1 className="text-lg font-semibold tracking-tight text-[#141413]">
                Steel Surface Defect Inspector
              </h1>
              <p className="text-xs text-[#6B675E]">
                RF-DETR Small fine-tuned on NEU-DET &middot; Serverless Modal
                API
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <Badge
              variant="secondary"
              className="border border-[#E5E1D8] bg-white font-mono text-[#141413]"
            >
              mAP@50: 68.43%
            </Badge>
            <Badge
              variant="secondary"
              className="border border-[#E5E1D8] bg-white font-mono text-[#141413]"
            >
              26.2 FPS (T4 GPU)
            </Badge>
            <a
              href={`${API_URL}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-md border border-[#141413] bg-[#141413] px-3 py-1.5 text-xs font-medium text-[#F6F4EE] transition hover:bg-[#2A2926]"
            >
              API Docs
              <ExternalLink className="h-3.5 w-3.5" />
            </a>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-6 px-4 py-6 sm:px-6">
        {/* One-Click NEU-DET Sample Strip */}
        <Card className="border-[#E5E1D8] bg-white shadow-xs">
          <CardHeader className="pb-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Sparkles className="h-4 w-4 text-[#141413]" />
                <CardTitle className="text-sm font-semibold text-[#141413]">
                  Quick Test Samples (NEU-DET Validation Set)
                </CardTitle>
              </div>
              <span className="text-xs text-[#6B675E]">
                Click any steel tile to run live RF-DETR inference
              </span>
            </div>
          </CardHeader>
          <CardContent>
            <div className="grid grid-cols-2 gap-2.5 sm:grid-cols-3 lg:grid-cols-6">
              {SAMPLES.map((sample) => {
                const isActive = activeSample === sample.filename;
                return (
                  <button
                    key={sample.filename}
                    type="button"
                    disabled={loading}
                    onClick={() => handleSampleClick(sample)}
                    className={`group flex items-center gap-2.5 rounded-lg border p-2 text-left transition ${
                      isActive
                        ? "border-[#141413] bg-[#141413] text-[#F6F4EE]"
                        : "border-[#E5E1D8] bg-[#FAF9F5] text-[#141413] hover:border-[#141413]/50 hover:bg-[#F2EFE8]"
                    } disabled:cursor-not-allowed disabled:opacity-50`}
                  >
                    <img
                      src={sample.path}
                      alt={sample.label}
                      className="h-10 w-10 shrink-0 rounded object-cover ring-1 ring-black/15"
                    />
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span
                          className="h-2 w-2 shrink-0 rounded-full"
                          style={{
                            backgroundColor: getColor(sample.defectClass),
                          }}
                        />
                        <p className="truncate text-xs font-medium">
                          {sample.label}
                        </p>
                      </div>
                      <p
                        className={`truncate text-[10px] ${
                          isActive ? "text-[#C7C2B8]" : "text-[#7A756B]"
                        }`}
                      >
                        {sample.filename}
                      </p>
                    </div>
                  </button>
                );
              })}
            </div>
          </CardContent>
        </Card>

        {/* Main Two-Column Workstation */}
        <div className="grid gap-6 lg:grid-cols-[370px_1fr]">
          {/* Left Panel: Upload, Controls & Detections */}
          <div className="space-y-6">
            <Card className="border-[#E5E1D8] bg-white shadow-xs">
              <CardHeader className="pb-3">
                <CardTitle className="text-base font-semibold text-[#141413]">
                  Inspection Controls
                </CardTitle>
                <CardDescription className="text-xs text-[#6B675E]">
                  Upload a hot-rolled steel surface image and tune confidence
                </CardDescription>
              </CardHeader>

              <CardContent className="space-y-5">
                {/* Drag and Drop Uploader */}
                <div
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  onClick={() => fileInputRef.current?.click()}
                  className={`cursor-pointer rounded-xl border-2 border-dashed p-5 text-center transition ${
                    isDragging
                      ? "border-[#141413] bg-[#EFECE4]"
                      : "border-[#D6D1C6] bg-[#FAF9F5] hover:border-[#141413] hover:bg-[#F3F0E8]"
                  }`}
                >
                  <input
                    ref={fileInputRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) =>
                      handleFileSelect(e.target.files?.[0] || null)
                    }
                  />
                  <Upload className="mx-auto mb-2 h-6 w-6 text-[#6B675E]" />
                  <p className="text-sm font-medium text-[#141413]">
                    {selectedFile
                      ? selectedFile.name
                      : "Drop steel image or click to browse"}
                  </p>
                  <p className="mt-1 text-xs text-[#7A756B]">
                    Supports JPG, PNG, WebP (NEU-DET 200&times;200 or custom)
                  </p>
                </div>

                {/* Live Confidence Threshold Slider */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between text-sm">
                    <div>
                      <span className="font-medium text-[#141413]">
                        Confidence Threshold
                      </span>
                      <p className="text-[11px] text-[#7A756B]">
                        Filters detections live without re-running API
                      </p>
                    </div>
                    <Badge
                      variant="outline"
                      className="border-[#141413]/20 bg-[#F6F4EE] font-mono text-[#141413]"
                    >
                      {Math.round(threshold * 100)}%
                    </Badge>
                  </div>
                  <Slider
                    min={API_FLOOR_THRESHOLD}
                    max={0.95}
                    step={0.05}
                    value={[threshold]}
                    onValueChange={(val) => {
                      const next = Array.isArray(val) ? val[0] : val;
                      if (typeof next === "number") setThreshold(next);
                    }}
                  />
                  <div className="flex justify-between text-[11px] text-[#7A756B]">
                    <span>
                      {Math.round(API_FLOOR_THRESHOLD * 100)}% (High Recall)
                    </span>
                    <span>95% (High Precision)</span>
                  </div>
                </div>

                <Separator className="bg-[#ECE8DF]" />

                {/* Overlay Display Switches */}
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="flex items-center gap-2 text-sm text-[#141413]">
                      <Layers className="h-4 w-4 text-[#6B675E]" />
                      Show Bounding Boxes
                    </span>
                    <Switch
                      checked={showBoxes}
                      onCheckedChange={(checked) =>
                        setShowBoxes(Boolean(checked))
                      }
                    />
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm text-[#141413]">
                      Show Confidence Labels
                    </span>
                    <Switch
                      checked={showLabels}
                      disabled={!showBoxes}
                      onCheckedChange={(checked) =>
                        setShowLabels(Boolean(checked))
                      }
                    />
                  </div>
                </div>

                {/* Run Action */}
                <Button
                  className="w-full bg-[#141413] font-semibold text-[#F6F4EE] hover:bg-[#2A2926]"
                  size="lg"
                  disabled={!selectedFile || loading}
                  onClick={() =>
                    selectedFile && runInspection(selectedFile, threshold)
                  }
                >
                  {loading ? (
                    <>
                      <Loader2 className="mr-2 h-4 w-4 animate-spin" />
                      Running RF-DETR Inference...
                    </>
                  ) : (
                    <>
                      <ScanSearch className="mr-2 h-4 w-4" />
                      Run Defect Inspection
                    </>
                  )}
                </Button>

                {error && (
                  <div className="rounded-lg border border-red-300 bg-red-50 p-3 text-xs text-red-700">
                    {error}
                  </div>
                )}
              </CardContent>
            </Card>

            {/* Telemetry & Detection Results Card */}
            {result && (
              <Card className="border-[#E5E1D8] bg-white shadow-xs">
                <CardHeader className="pb-3">
                  <CardTitle className="text-base font-semibold text-[#141413]">
                    Inspection Summary
                  </CardTitle>
                </CardHeader>
                <CardContent className="space-y-4">
                  {/* KPI Grid */}
                  <div className="grid grid-cols-3 gap-2">
                    <div className="rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] p-2.5 text-center">
                      <p className="text-[11px] text-[#6B675E]">Defects</p>
                      <p className="mt-0.5 text-base font-semibold text-[#141413]">
                        {isRejectedNonSteel
                          ? "—"
                          : thresholdedDetections.length}
                      </p>
                    </div>
                    <div className="rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] p-2.5 text-center">
                      <p className="text-[11px] text-[#6B675E]">Latency</p>
                      <p className="mt-0.5 font-mono text-base font-semibold text-[#141413]">
                        {Math.round(result.latency_ms)} ms
                      </p>
                    </div>
                    <div className="rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] p-2.5 text-center">
                      <p className="text-[11px] text-[#6B675E]">Size</p>
                      <p className="mt-0.5 font-mono text-sm font-semibold text-[#141413]">
                        {result.image_size.width}&times;
                        {result.image_size.height}
                      </p>
                    </div>
                  </div>

                  {isRejectedNonSteel ? (
                    <div className="space-y-3 rounded-lg border border-amber-300 bg-amber-50 p-3.5 text-xs text-amber-950">
                      <div className="flex items-start gap-2.5">
                        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                        <div className="space-y-1">
                          <p className="font-semibold text-amber-950">
                            Not a Steel Surface Image
                          </p>
                          <p className="leading-relaxed text-amber-900">
                            {result.warning ||
                              "Upload did not pass the OpenCV + CLIP steel surface check."}
                          </p>
                        </div>
                      </div>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={!selectedFile || loading}
                        onClick={() =>
                          selectedFile &&
                          runInspection(selectedFile, threshold, true)
                        }
                        className="h-7 w-full border-amber-400 bg-white text-xs text-amber-950 hover:bg-amber-100"
                      >
                        Run RF-DETR Anyway (Bypass Filter)
                      </Button>
                    </div>
                  ) : (
                    <>
                      {/* Per-Class Filter Pills */}
                      {detectedClasses.length > 0 && (
                        <div className="space-y-2">
                          <p className="text-xs font-medium text-[#6B675E]">
                            Filter by Class
                          </p>
                          <div className="flex flex-wrap gap-1.5">
                            <button
                              type="button"
                              onClick={() => setSelectedClassFilter(null)}
                              className={`rounded-full border px-2.5 py-1 text-xs font-medium transition ${
                                activeClassFilter === null
                                  ? "border-[#141413] bg-[#141413] text-[#F6F4EE]"
                                  : "border-[#E5E1D8] bg-[#FAF9F5] text-[#6B675E] hover:border-[#141413]/40 hover:text-[#141413]"
                              }`}
                            >
                              All ({thresholdedDetections.length})
                            </button>
                            {detectedClasses.map(([cls, count]) => (
                              <button
                                key={cls}
                                type="button"
                                onClick={() =>
                                  setSelectedClassFilter(
                                    activeClassFilter === cls ? null : cls
                                  )
                                }
                                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs font-medium capitalize transition ${
                                  activeClassFilter === cls
                                    ? "border-[#141413] bg-[#141413] text-[#F6F4EE]"
                                    : "border-[#E5E1D8] bg-[#FAF9F5] text-[#141413] hover:border-[#141413]/40"
                                }`}
                              >
                                <span
                                  className="h-2 w-2 rounded-full"
                                  style={{ backgroundColor: getColor(cls) }}
                                />
                                {formatLabel(cls)} ({count})
                              </button>
                            ))}
                          </div>
                        </div>
                      )}

                      {/* Interactive Detections List */}
                      {visibleDetections.length === 0 ? (
                        <div className="rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] p-4 text-center text-xs text-[#6B675E]">
                          {hiddenBelowThresholdCount > 0 ? (
                            <>
                              No defects above {Math.round(threshold * 100)}%.{" "}
                              <span className="font-medium text-[#141413]">
                                {hiddenBelowThresholdCount} lower-confidence
                                detection
                                {hiddenBelowThresholdCount === 1 ? "" : "s"}
                              </span>{" "}
                              found down to{" "}
                              {Math.round(API_FLOOR_THRESHOLD * 100)}%
                              &mdash;slide left to reveal.
                            </>
                          ) : (
                            <>
                              No defects detected above{" "}
                              {Math.round(API_FLOOR_THRESHOLD * 100)}%
                              confidence.
                            </>
                          )}
                        </div>
                      ) : (
                        <div className="space-y-1.5">
                          <div className="flex items-center justify-between text-xs text-[#6B675E]">
                            <span className="font-medium">
                              Detections (hover to isolate box)
                            </span>
                            {hiddenBelowThresholdCount > 0 && (
                              <span className="text-[11px] text-[#7A756B]">
                                +{hiddenBelowThresholdCount} below{" "}
                                {Math.round(threshold * 100)}%
                              </span>
                            )}
                          </div>
                          <div className="max-h-64 space-y-1.5 overflow-y-auto pr-1">
                            {visibleDetections.map(({ det, originalIdx }) => (
                              <div
                                key={originalIdx}
                                onMouseEnter={() => setHoveredIdx(originalIdx)}
                                onMouseLeave={() => setHoveredIdx(null)}
                                className={`flex items-center justify-between rounded-lg border px-3 py-2 text-sm transition ${
                                  hoveredIdx === originalIdx
                                    ? "border-[#141413] bg-[#F2EFE8]"
                                    : "border-[#E5E1D8] bg-[#FAF9F5] hover:border-[#141413]/40"
                                }`}
                              >
                                <div className="flex items-center gap-2.5">
                                  <span
                                    className="h-2.5 w-2.5 shrink-0 rounded-full"
                                    style={{
                                      backgroundColor: getColor(
                                        det.defect_type
                                      ),
                                    }}
                                  />
                                  <div>
                                    <p className="font-medium capitalize text-[#141413]">
                                      {formatLabel(det.defect_type)}
                                    </p>
                                    <p className="font-mono text-[10px] text-[#7A756B]">
                                      [
                                      {det.bbox_xyxy
                                        .map((v) => Math.round(v))
                                        .join(", ")}
                                      ]
                                    </p>
                                  </div>
                                </div>
                                <Badge
                                  variant="secondary"
                                  className="border border-[#E5E1D8] bg-white font-mono text-[#141413]"
                                >
                                  {(det.confidence * 100).toFixed(1)}%
                                </Badge>
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </CardContent>
              </Card>
            )}
          </div>

          {/* Right Panel: Interactive Canvas & JSON Tabs */}
          <Card className="border-[#E5E1D8] bg-white shadow-xs">
            <Tabs
              value={activeTab}
              onValueChange={(val) => setActiveTab(String(val))}
              className="flex h-full flex-col"
            >
              <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-3 pb-3">
                <div>
                  <CardTitle className="text-base font-semibold text-[#141413]">
                    Inspection Viewport
                  </CardTitle>
                  <CardDescription className="text-xs text-[#6B675E]">
                    Scroll to zoom &middot; Drag to pan micro-defects
                  </CardDescription>
                </div>

                <TabsList className="border border-[#E5E1D8] bg-[#F6F4EE]">
                  <TabsTrigger value="inspector" className="gap-1.5 text-xs">
                    <ImageIcon className="h-3.5 w-3.5" />
                    Canvas Overlay
                  </TabsTrigger>
                  <TabsTrigger value="json" className="gap-1.5 text-xs">
                    <Code2 className="h-3.5 w-3.5" />
                    Raw JSON
                  </TabsTrigger>
                </TabsList>
              </CardHeader>

              <CardContent className="flex-1">
                <TabsContent value="inspector" className="mt-0">
                  {previewUrl ? (
                    <TransformWrapper
                      initialScale={1}
                      minScale={0.6}
                      maxScale={5}
                      centerOnInit
                    >
                      {({ zoomIn, zoomOut, resetTransform }) => (
                        <div className="space-y-3">
                          {/* Non-steel gatekeeper banner */}
                          {isRejectedNonSteel && (
                            <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-amber-300 bg-amber-50 px-3.5 py-2.5 text-xs text-amber-950">
                              <div className="flex items-start gap-2.5">
                                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
                                <div>
                                  <span className="font-semibold">
                                    Out-of-distribution image blocked:
                                  </span>{" "}
                                  {result?.warning}
                                </div>
                              </div>
                              <Button
                                type="button"
                                variant="outline"
                                size="sm"
                                disabled={!selectedFile || loading}
                                onClick={() =>
                                  selectedFile &&
                                  runInspection(selectedFile, threshold, true)
                                }
                                className="h-7 shrink-0 border-amber-400 bg-white text-xs text-amber-950 hover:bg-amber-100"
                              >
                                Run Anyway
                              </Button>
                            </div>
                          )}

                          {/* Canvas Toolbar */}
                          <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] px-3 py-2">
                            <div className="flex items-center gap-1.5">
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                className="h-8 px-2.5 text-[#141413] hover:bg-[#ECE8DF]"
                                onClick={() => zoomIn()}
                              >
                                <ZoomIn className="mr-1 h-4 w-4" />
                                Zoom In
                              </Button>
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                className="h-8 px-2.5 text-[#141413] hover:bg-[#ECE8DF]"
                                onClick={() => zoomOut()}
                              >
                                <ZoomOut className="mr-1 h-4 w-4" />
                                Out
                              </Button>
                              <Button
                                type="button"
                                variant="ghost"
                                size="sm"
                                className="h-8 px-2.5 text-[#141413] hover:bg-[#ECE8DF]"
                                onClick={() => resetTransform()}
                              >
                                <RotateCcw className="mr-1 h-3.5 w-3.5" />
                                Reset
                              </Button>
                            </div>

                            <Button
                              type="button"
                              variant="outline"
                              size="sm"
                              disabled={!result}
                              onClick={handleDownloadCanvas}
                              className="h-8 border-[#141413]/25 bg-white text-xs text-[#141413] hover:bg-[#F6F4EE]"
                            >
                              <Download className="mr-1.5 h-3.5 w-3.5" />
                              Export PNG
                            </Button>
                          </div>

                          {/* Zoomable Canvas Stage */}
                          <div className="relative flex h-[500px] items-center justify-center overflow-hidden rounded-xl border border-[#E5E1D8] bg-[#EDEAE2]">
                            <TransformComponent
                              wrapperStyle={{ width: "100%", height: "100%" }}
                              contentStyle={{
                                width: "100%",
                                height: "100%",
                                display: "flex",
                                alignItems: "center",
                                justifyContent: "center",
                              }}
                            >
                              <canvas
                                ref={canvasRef}
                                className="block max-h-[450px] max-w-full rounded shadow-md"
                                style={{ width: "auto", height: "auto" }}
                              />
                            </TransformComponent>

                            {loading && (
                              <div className="absolute inset-0 flex flex-col items-center justify-center gap-3 bg-[#F6F4EE]/80 backdrop-blur-xs">
                                <Loader2 className="h-9 w-9 animate-spin text-[#141413]" />
                                <div className="text-center">
                                  <p className="text-sm font-medium text-[#141413]">
                                    Running RF-DETR Inference...
                                  </p>
                                  <p className="mt-1 text-xs text-[#6B675E]">
                                    First request after idle may take a few
                                    seconds to warm up Modal
                                  </p>
                                </div>
                              </div>
                            )}
                          </div>
                        </div>
                      )}
                    </TransformWrapper>
                  ) : (
                    <div className="flex h-[545px] flex-col items-center justify-center rounded-xl border border-dashed border-[#D6D1C6] bg-[#FAF9F5] p-8 text-center">
                      <ScanSearch className="mb-3 h-10 w-10 text-[#9B9589]" />
                      <p className="text-sm font-medium text-[#141413]">
                        No steel image loaded yet
                      </p>
                      <p className="mt-1 max-w-sm text-xs text-[#6B675E]">
                        Pick one of the 6 NEU-DET validation samples above or
                        drop your own image on the left to inspect surface
                        defects.
                      </p>
                    </div>
                  )}
                </TabsContent>

                <TabsContent value="json" className="mt-0">
                  <div className="space-y-3">
                    <div className="flex items-center justify-between rounded-lg border border-[#E5E1D8] bg-[#FAF9F5] px-3 py-2">
                      <span className="font-mono text-xs text-[#6B675E]">
                        POST /predict?threshold={API_FLOOR_THRESHOLD.toFixed(2)}{" "}
                        &middot; showing &ge;{Math.round(threshold * 100)}%
                      </span>
                      <Button
                        type="button"
                        variant="outline"
                        size="sm"
                        disabled={!filteredResult}
                        onClick={handleCopyJson}
                        className="h-8 border-[#141413]/25 bg-white text-xs text-[#141413] hover:bg-[#F6F4EE]"
                      >
                        {copiedJson ? (
                          <>
                            <Check className="mr-1.5 h-3.5 w-3.5 text-emerald-600" />
                            Copied
                          </>
                        ) : (
                          <>
                            <Copy className="mr-1.5 h-3.5 w-3.5" />
                            Copy JSON
                          </>
                        )}
                      </Button>
                    </div>

                    <pre className="h-[500px] overflow-auto rounded-xl border border-[#141413] bg-[#181817] p-4 font-mono text-xs leading-relaxed text-[#F3F1EA]">
                      {filteredResult
                        ? JSON.stringify(filteredResult, null, 2)
                        : "// Run an inspection to inspect the live FastAPI JSON response here."}
                    </pre>
                  </div>
                </TabsContent>
              </CardContent>
            </Tabs>
          </Card>
        </div>
      </main>
    </div>
  );
}