import React, { useEffect, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import {
    Activity,
    AlertCircle,
    ArrowRight,
    Camera,
    CameraOff,
    Check,
    Cpu,
    FileImage,
    History as HistoryIcon,
    BarChart3,
    FlaskConical,
    Trash2,
    RefreshCw,
    ImagePlus,
    LoaderCircle,
    LockKeyhole,
    LogOut,
    Moon,
    ScanFace,
    ShieldCheck,
    Sun,
    Upload,
    X
} from "lucide-react";

// Works both with the local one-click launcher and sibling VS Code Dev Tunnels.
const API_URL = (() => {
    if (typeof window === "undefined") return "http://127.0.0.1:8000";
    const host = window.location.hostname;
    if (host.endsWith(".devtunnels.ms")) {
        return `https://${host.replace("-3000.", "-8000.")}`;
    }
    return `${window.location.protocol}//${host}:8000`;
})();

const expressions = [
    { id: "anger", name: "Anger" },
    { id: "disgust", name: "Disgust" },
    { id: "fear", name: "Fear" },
    { id: "happiness", name: "Happiness" },
    { id: "neutral", name: "Neutral" },
    { id: "sadness", name: "Sadness" },
    { id: "surprise", name: "Surprise" }
];

function formatFileSize(bytes) {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function ProtectedHistoryImage({ entryId, apiKey, filename }) {
    const [source, setSource] = useState("");
    const [failed, setFailed] = useState(false);

    useEffect(() => {
        let active = true;
        let objectUrl = "";
        setSource("");
        setFailed(false);
        fetch(`${API_URL}/history/${entryId}/image`, {
            headers: { "X-API-Key": apiKey }
        })
            .then((response) => {
                if (!response.ok) throw new Error("Image unavailable");
                return response.blob();
            })
            .then((blob) => {
                if (!active) return;
                objectUrl = URL.createObjectURL(blob);
                setSource(objectUrl);
            })
            .catch(() => { if (active) setFailed(true); });
        return () => {
            active = false;
            if (objectUrl) URL.revokeObjectURL(objectUrl);
        };
    }, [entryId, apiKey]);

    if (failed) return <div className="history-thumb history-thumb-placeholder"><FileImage size={21}/><span>Preview unavailable</span></div>;
    return source
        ? <img className="history-thumb" src={source} alt={`Stored upload ${filename}`} loading="lazy" />
        : <div className="history-thumb history-thumb-placeholder">Loading preview…</div>;
}

function App() {
    const [file, setFile] = useState(null);
    const [preview, setPreview] = useState(null);
    const [dragging, setDragging] = useState(false);
    const [loading, setLoading] = useState(false);
    const [result, setResult] = useState(null);
    const [selectedFaceIndex, setSelectedFaceIndex] = useState(0);
    const [error, setError] = useState("");
    const [theme, setTheme] = useState("light");
    const [activeView, setActiveView] = useState("analysis");
    const [authStatus, setAuthStatus] = useState("checking");
    const [apiKey, setApiKey] = useState("");
    const [apiKeyInput, setApiKeyInput] = useState("");
    const [authError, setAuthError] = useState("");
    const [privacyMode, setPrivacyMode] = useState(true);
    const [calibrationData, setCalibrationData] = useState(null);
    const [calibrationLoading, setCalibrationLoading] = useState(false);
    const [calibrationError, setCalibrationError] = useState("");
    const [evaluation, setEvaluation] = useState(null);
    const [evaluationLoading, setEvaluationLoading] = useState(false);
    const [evaluationError, setEvaluationError] = useState("");
    const [historyData, setHistoryData] = useState({ items: [], total: 0, retentionDays: 30 });
    const [historyLoading, setHistoryLoading] = useState(false);
    const [historyError, setHistoryError] = useState("");
    const [historyQuery, setHistoryQuery] = useState("");
    const [distribution, setDistribution] = useState(null);
    const [distributionPeriod, setDistributionPeriod] = useState("all");
    const [distributionLoading, setDistributionLoading] = useState(false);
    const [distributionError, setDistributionError] = useState("");
    const [ablationData, setAblationData] = useState(null);
    const [ablationLoading, setAblationLoading] = useState(false);
    const [ablationError, setAblationError] = useState("");
    const [ablationReload, setAblationReload] = useState(0);
    const [webcamActive, setWebcamActive] = useState(false);
    const [webcamStarting, setWebcamStarting] = useState(false);
    const [webcamError, setWebcamError] = useState("");
    const [webcamFaces, setWebcamFaces] = useState([]);
    const [webcamLatency, setWebcamLatency] = useState(null);
    const [webcamUpdated, setWebcamUpdated] = useState(null);
    const inputRef = useRef(null);
    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const webcamStreamRef = useRef(null);
    const webcamTimerRef = useRef(null);
    const webcamBusyRef = useRef(false);
    const evaluationRequestedRef = useRef(false);

    const apiFetch = async (url, options = {}) => {
        const headers = new Headers(options.headers || {});
        if (apiKey) headers.set("X-API-Key", apiKey);
        const response = await fetch(url, { ...options, headers });
        if (response.status === 401) {
            try { window.sessionStorage.removeItem("facesense_api_key"); } catch { /* storage may be disabled */ }
            setApiKey("");
            setAuthStatus("locked");
            setAuthError("The API rejected this session key. Enter the current FACESENSE_API_KEY from .env.");
        }
        return response;
    };

    const verifyApiKey = async (event) => {
        event?.preventDefault?.();
        const candidate = apiKeyInput.trim();
        if (!candidate) {
            setAuthError("Enter the API key shown in the project's .env file.");
            return;
        }
        setAuthError("");
        try {
            const response = await fetch(`${API_URL}/auth/verify`, {
                method: "POST",
                headers: { "X-API-Key": candidate }
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok || !data.authenticated) throw new Error(data.detail || "The API key was not accepted.");
            window.sessionStorage.setItem("facesense_api_key", candidate);
            setApiKey(candidate);
            setApiKeyInput("");
            setAuthStatus("authenticated");
            setAuthError("");
        } catch (err) {
            setAuthError(err?.message || "Could not verify the API key.");
        }
    };

    const lockApplication = () => {
        if (webcamStreamRef.current) stopWebcam();
        try { window.sessionStorage.removeItem("facesense_api_key"); } catch { /* storage may be disabled */ }
        setApiKey("");
        setAuthStatus("locked");
        setAuthError("");
        setResult(null);
    };

    useEffect(() => {
        let active = true;
        const initialiseAuth = async () => {
            try {
                const configResponse = await fetch(`${API_URL}/auth/config`);
                if (!configResponse.ok) throw new Error("Could not reach the FaceSense authentication service.");
                const config = await configResponse.json();
                if (!active) return;
                setPrivacyMode(config.privacy_mode_default !== false);
                const savedKey = window.sessionStorage.getItem("facesense_api_key") || "";
                if (!config.auth_required) {
                    setAuthStatus("authenticated");
                    return;
                }
                if (!savedKey) {
                    setAuthStatus("locked");
                    return;
                }
                const verifyResponse = await fetch(`${API_URL}/auth/verify`, {
                    method: "POST",
                    headers: { "X-API-Key": savedKey }
                });
                if (!active) return;
                if (verifyResponse.ok) {
                    setApiKey(savedKey);
                    setAuthStatus("authenticated");
                } else {
                    window.sessionStorage.removeItem("facesense_api_key");
                    setAuthStatus("locked");
                }
            } catch (err) {
                if (active) {
                    setAuthStatus("error");
                    setAuthError(err?.message || "The backend is unavailable.");
                }
            }
        };
        void initialiseAuth();
        return () => { active = false; };
    }, []);

    useEffect(() => {
        if (!file) {
            setPreview(null);
            return undefined;
        }

        const objectUrl = URL.createObjectURL(file);
        setPreview(objectUrl);
        return () => URL.revokeObjectURL(objectUrl);
    }, [file]);

    const selectFile = (selectedFile) => {
        if (!selectedFile) return;

        const validTypes = ["image/jpeg", "image/png", "image/webp"];
        if (!validTypes.includes(selectedFile.type)) {
            setError("Choose a JPG, PNG or WEBP image.");
            return;
        }

        if (selectedFile.size > 10 * 1024 * 1024) {
            setError("The image must be smaller than 10 MB.");
            return;
        }

        setFile(selectedFile);
        setResult(null);
        setSelectedFaceIndex(0);
        setError("");
    };

    const handleDrop = (event) => {
        event.preventDefault();
        setDragging(false);
        selectFile(event.dataTransfer.files?.[0]);
    };

    const clearImage = () => {
        setFile(null);
        setResult(null);
        setSelectedFaceIndex(0);
        setError("");
        if (inputRef.current) inputRef.current.value = "";
    };

    const analyzeImage = async () => {
        if (!file || loading) return;

        setLoading(true);
        setError("");
        setResult(null);

        try {
            const formData = new FormData();
            formData.append("file", file);
            formData.append("privacy_mode", String(privacyMode));

            const response = await apiFetch(`${API_URL}/predict`, {
                method: "POST",
                body: formData
            });
            const data = await response.json().catch(() => ({}));

            if (!response.ok) {
                throw new Error(data.detail || `Prediction failed (${response.status}).`);
            }

            const normalizeFace = (face, index) => {
                const rawProbabilities = face.probabilities || {};
                const values = Object.fromEntries(
                    expressions.map(({ id }) => [id, Number(rawProbabilities[id] ?? 0)])
                );
                const largestValue = Math.max(...Object.values(values));
                const multiplier = largestValue <= 1 ? 100 : 1;
                const probabilities = Object.fromEntries(
                    Object.entries(values).map(([key, value]) => [key, value * multiplier])
                );
                const prediction = String(face.prediction || "").toLowerCase();
                if (!expressions.some((item) => item.id === prediction)) {
                    throw new Error(`The server returned an unrecognised label for face ${index + 1}.`);
                }
                const rawConfidence = Number(face.confidence);
                return {
                    faceId: Number(face.face_id) || index + 1,
                    bbox: face.bbox || null,
                    detectionConfidence: Number(face.bbox?.detection_confidence ?? 0),
                    prediction,
                    probabilities,
                    confidence: Number.isFinite(rawConfidence)
                        ? rawConfidence * (rawConfidence <= 1 ? 100 : 1)
                        : probabilities[prediction],
                    inferenceTime: Number.isFinite(Number(face.inference_time_ms))
                        ? Number(face.inference_time_ms)
                        : null,
                    faceCropImage: face.face_crop_image || null,
                    gradcamImage: face.gradcam_image || null,
                    quality: face.quality || null,
                    uncertainty: face.uncertainty || null,
                    calibration: face.calibration || null
                };
            };

            const facePayload = Array.isArray(data.faces) && data.faces.length
                ? data.faces
                : [{
                    face_id: 1,
                    prediction: data.prediction || data.predicted_expression,
                    probabilities: data.probabilities,
                    confidence: data.confidence
                }];
            const faces = facePayload.map(normalizeFace);

            setResult({
                faces,
                faceCount: Number(data.face_count) || faces.length,
                imageWidth: Number(data.image_width) || 0,
                imageHeight: Number(data.image_height) || 0,
                inferenceTime: Number.isFinite(Number(data.inference_time_ms))
                    ? Number(data.inference_time_ms)
                    : null,
                device: data.device || null,
                stored: Boolean(data.stored),
                privacyMode: Boolean(data.privacy_mode),
                explanationMethod: data.explanation_method || "Grad-CAM",
                historyId: Number(data.history_id) || null
            });
            setSelectedFaceIndex(0);
        } catch (err) {
            const message = err?.message || "An unexpected error occurred.";
            setError(
                message.includes("Failed to fetch")
                    ? "Cannot reach the prediction server. Check that the FastAPI server and its forwarded port are running."
                    : message
            );
        } finally {
            setLoading(false);
        }
    };

    const openEvaluation = async () => {
        if (webcamStreamRef.current) stopWebcam();
        setActiveView("evaluation");
        if (evaluationRequestedRef.current) return;
        evaluationRequestedRef.current = true;
        setEvaluationLoading(true);
        setEvaluationError("");
        try {
            const response = await apiFetch(`${API_URL}/model/evaluation`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Could not load evaluation (${response.status}).`);
            setEvaluation(data);
        } catch (err) {
            setEvaluationError(err?.message || "Could not load model evaluation.");
            evaluationRequestedRef.current = false;
        } finally {
            setEvaluationLoading(false);
        }
    };

    const openCalibration = async () => {
        if (webcamStreamRef.current) stopWebcam();
        setActiveView("calibration");
        setCalibrationLoading(true);
        setCalibrationError("");
        try {
            const response = await apiFetch(`${API_URL}/model/calibration`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Could not load calibration status (${response.status}).`);
            setCalibrationData(data);
        } catch (err) {
            setCalibrationError(err?.message || "Could not load calibration status.");
        } finally {
            setCalibrationLoading(false);
        }
    };

    const loadHistory = async () => {
        if (webcamStreamRef.current) stopWebcam();
        setActiveView("history");
        setHistoryLoading(true);
        setHistoryError("");
        try {
            const response = await apiFetch(`${API_URL}/history?limit=100&offset=0`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Could not load history (${response.status}).`);
            setHistoryData({ items: Array.isArray(data.items) ? data.items : [], total: Number(data.total) || 0, retentionDays: Number(data.retention_days ?? 30) });
        } catch (err) {
            setHistoryError(err?.message || "Could not load prediction history.");
        } finally {
            setHistoryLoading(false);
        }
    };

    const deleteHistoryEntry = async (entryId) => {
        if (!window.confirm("Delete this prediction and its stored image? The image can be uploaded again afterwards.")) return;
        try {
            const response = await apiFetch(`${API_URL}/history/${entryId}`, { method: "DELETE" });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Delete failed (${response.status}).`);
            await loadHistory();
        } catch (err) {
            setHistoryError(err?.message || "Could not delete this history entry.");
        }
    };

    const clearHistory = async () => {
        if (!window.confirm("Clear all prediction history and delete all associated uploaded images?")) return;
        try {
            const response = await apiFetch(`${API_URL}/history`, { method: "DELETE" });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Clear history failed (${response.status}).`);
            setHistoryData((current) => ({ items: [], total: 0, retentionDays: current.retentionDays }));
            setHistoryError("");
        } catch (err) {
            setHistoryError(err?.message || "Could not clear prediction history.");
        }
    };

    const loadDistribution = async (period = distributionPeriod) => {
        if (webcamStreamRef.current) stopWebcam();
        setActiveView("distribution");
        setDistributionPeriod(period);
        setDistributionLoading(true);
        setDistributionError("");
        try {
            const response = await apiFetch(`${API_URL}/analytics/expression-distribution?period=${encodeURIComponent(period)}`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Could not load distribution (${response.status}).`);
            setDistribution(data);
        } catch (err) {
            setDistributionError(err?.message || "Could not load expression distribution.");
        } finally {
            setDistributionLoading(false);
        }
    };

    const downloadAblationCsv = async () => {
        try {
            const response = await apiFetch(`${API_URL}/research/ablation/download`);
            if (!response.ok) {
                const data = await response.json().catch(() => ({}));
                throw new Error(data.detail || "Could not download the ablation CSV.");
            }
            const blob = await response.blob();
            const objectUrl = URL.createObjectURL(blob);
            const link = document.createElement("a");
            link.href = objectUrl;
            link.download = "pipeline_ablation_latest.csv";
            document.body.appendChild(link);
            link.click();
            link.remove();
            URL.revokeObjectURL(objectUrl);
        } catch (err) {
            setAblationError(err?.message || "Could not download the ablation CSV.");
        }
    };

    const openAblation = async () => {
        if (webcamStreamRef.current) stopWebcam();
        setActiveView("ablation");
        setAblationLoading(true);
        setAblationError("");
        try {
            const response = await apiFetch(`${API_URL}/research/ablation?refresh=${ablationReload}`);
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Could not load ablation results (${response.status}).`);
            setAblationData(data);
        } catch (err) {
            setAblationError(err?.message || "Could not load ablation results.");
        } finally {
            setAblationLoading(false);
        }
    };

    const normalizeLiveFaces = (faces) => (Array.isArray(faces) ? faces : []).map((face, index) => ({
        faceId: Number(face.face_id) || index + 1,
        bbox: face.bbox || null,
        prediction: String(face.prediction || "").toLowerCase(),
        confidence: Number(face.confidence) || 0,
        quality: face.quality || null,
        uncertainty: face.uncertainty || null,
        calibration: face.calibration || null,
    }));

    const captureWebcamFrame = async () => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        if (!video || !canvas || video.readyState < 2 || webcamBusyRef.current) return;

        webcamBusyRef.current = true;
        try {
            const sourceWidth = video.videoWidth;
            const sourceHeight = video.videoHeight;
            if (!sourceWidth || !sourceHeight) return;

            const scale = Math.min(1, 640 / sourceWidth);
            canvas.width = Math.round(sourceWidth * scale);
            canvas.height = Math.round(sourceHeight * scale);
            const context = canvas.getContext("2d", { alpha: false });
            context.drawImage(video, 0, 0, canvas.width, canvas.height);

            const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/jpeg", 0.78));
            if (!blob) throw new Error("Could not capture a camera frame.");

            const formData = new FormData();
            formData.append("file", blob, "webcam-frame.jpg");
            const response = await apiFetch(`${API_URL}/predict-frame`, { method: "POST", body: formData });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) throw new Error(data.detail || `Webcam analysis failed (${response.status}).`);

            setWebcamFaces(normalizeLiveFaces(data.faces));
            setWebcamLatency(Number.isFinite(Number(data.inference_time_ms)) ? Number(data.inference_time_ms) : null);
            setWebcamUpdated(new Date());
            setWebcamError("");
        } catch (err) {
            setWebcamError(err?.message || "Could not analyse the camera frame.");
        } finally {
            webcamBusyRef.current = false;
        }
    };

    const stopWebcam = () => {
        if (webcamTimerRef.current) {
            window.clearInterval(webcamTimerRef.current);
            webcamTimerRef.current = null;
        }
        if (webcamStreamRef.current) {
            webcamStreamRef.current.getTracks().forEach((track) => track.stop());
            webcamStreamRef.current = null;
        }
        if (videoRef.current) videoRef.current.srcObject = null;
        webcamBusyRef.current = false;
        setWebcamActive(false);
        setWebcamStarting(false);
        setWebcamFaces([]);
        setWebcamLatency(null);
        setWebcamUpdated(null);
        setWebcamError("");
    };

    const startWebcam = async () => {
        setActiveView("webcam");
        setWebcamError("");
        setWebcamStarting(true);
        try {
            if (!navigator.mediaDevices?.getUserMedia) {
                throw new Error("Camera access requires HTTPS or localhost and a supported browser.");
            }
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: false,
                video: {
                    facingMode: "user",
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                },
            });
            webcamStreamRef.current = stream;
            const video = videoRef.current;
            if (!video) throw new Error("Camera preview is not available.");
            video.srcObject = stream;
            await video.play();
            setWebcamActive(true);
            setWebcamStarting(false);
            await captureWebcamFrame();
            webcamTimerRef.current = window.setInterval(() => {
                void captureWebcamFrame();
            }, 1400);
        } catch (err) {
            stopWebcam();
            setWebcamError(err?.name === "NotAllowedError"
                ? "Camera permission was denied. Allow camera access in your browser and try again."
                : err?.message || "Unable to start the camera.");
        } finally {
            setWebcamStarting(false);
        }
    };

    useEffect(() => () => {
        if (webcamTimerRef.current) window.clearInterval(webcamTimerRef.current);
        if (webcamStreamRef.current) webcamStreamRef.current.getTracks().forEach((track) => track.stop());
    }, []);

    const activeFace = result?.faces?.[selectedFaceIndex] || result?.faces?.[0] || null;
    const highestExpression = activeFace
        ? expressions.find((item) => item.id === activeFace.prediction)
        : null;

    const sortedValues = activeFace
        ? expressions
              .map((item) => ({ ...item, value: activeFace.probabilities[item.id] ?? 0 }))
              .sort((a, b) => b.value - a.value)
        : [];

    const openFilePicker = () => {
        if (!inputRef.current) return;
        inputRef.current.value = "";
        inputRef.current.click();
    };

    if (authStatus !== "authenticated") {
        return (
            <div className="app-shell auth-shell" data-theme={theme}>
                <section className="auth-card" aria-labelledby="auth-title">
                    <div className="auth-brand-mark"><LockKeyhole size={23}/></div>
                    <p className="panel-kicker">PROTECTED LOCAL SERVICE</p>
                    <h1 id="auth-title">Unlock FaceSense AI</h1>
                    {authStatus === "checking" ? (
                        <p className="auth-description"><LoaderCircle className="spin" size={16}/> Checking the API connection…</p>
                    ) : (
                        <>
                            <p className="auth-description">Enter the access key generated in the project root <code>.env</code> file. The key is kept only in this browser tab's session storage.</p>
                            <form className="auth-form" onSubmit={verifyApiKey}>
                                <label htmlFor="facesense-api-key">API access key</label>
                                <input id="facesense-api-key" type="password" autoComplete="current-password" value={apiKeyInput} onChange={(event) => setApiKeyInput(event.target.value)} placeholder="Paste your FaceSense API key" />
                                <button className="analyze-button" type="submit"><LockKeyhole size={16}/> Unlock application</button>
                            </form>
                            {authError && <p className="auth-error" role="alert">{authError}</p>}
                            {authStatus === "error" && <button type="button" className="secondary-action" onClick={() => window.location.reload()}>Retry connection</button>}
                            <p className="auth-footnote"><ShieldCheck size={14}/> Keep this key private. Do not share it in screenshots, source code or public repositories.</p>
                        </>
                    )}
                    <button className="auth-theme-toggle" type="button" onClick={() => setTheme((current) => current === "light" ? "dark" : "light")}>{theme === "light" ? <Moon size={15}/> : <Sun size={15}/>} Change appearance</button>
                </section>
            </div>
        );
    }

    return (
        <div className="app-shell" data-theme={theme}>
            <header className="topbar">
                <a className="brand" href="#top" aria-label="Expression Lab home">
                    <span className="brand-mark"><ScanFace size={21} strokeWidth={1.8} /></span>
                    <span className="brand-copy">
                        <strong>Expression Lab</strong>
                        <small>FACIAL EXPRESSION ANALYSIS</small>
                    </span>
                </a>

                <nav className="main-nav" aria-label="Main navigation">
                    <button className={`nav-link ${activeView === "analysis" ? "active" : ""}`} type="button" onClick={() => { if (webcamStreamRef.current) stopWebcam(); setActiveView("analysis"); }}>Image analysis</button>
                    <button className={`nav-link ${activeView === "webcam" ? "active" : ""}`} type="button" onClick={() => setActiveView("webcam")}>Live camera</button>
                    <button className={`nav-link ${activeView === "evaluation" ? "active" : ""}`} type="button" onClick={openEvaluation}>Model evaluation</button>
                    <button className={`nav-link ${activeView === "calibration" ? "active" : ""}`} type="button" onClick={openCalibration}>Calibration</button>
                    <button className={`nav-link ${activeView === "history" ? "active" : ""}`} type="button" onClick={loadHistory}>History</button>
                    <button className={`nav-link ${activeView === "distribution" ? "active" : ""}`} type="button" onClick={() => loadDistribution("all")}>Distribution</button>
                    <button className={`nav-link ${activeView === "ablation" ? "active" : ""}`} type="button" onClick={openAblation}>Ablation study</button>
                </nav>

                <div className="topbar-tools">
                    <span className="model-pill"><span className="status-dot" />ResNet18 V2</span>
                    <button className="theme-toggle lock-button" type="button" onClick={lockApplication} title="Lock application" aria-label="Lock application"><LogOut size={16}/></button>
                    <button
                        className="theme-toggle"
                        type="button"
                        onClick={() => setTheme((current) => current === "light" ? "dark" : "light")}
                        aria-label={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
                        title={`Switch to ${theme === "light" ? "dark" : "light"} theme`}
                    >
                        {theme === "light" ? <Moon size={17} /> : <Sun size={17} />}
                    </button>
                </div>
            </header>

            <main className="main-container" id="top">
                {activeView === "analysis" && <>
                <section className="page-intro">
                    <div>
                        <div className="eyebrow"><span /> COMPUTER VISION <span className="eyebrow-divider">/</span> IMAGE CLASSIFICATION</div>
                        <h1>Facial expression analysis</h1>
                        <p className="page-description">
                            Upload a photograph to classify the visible facial expression across seven categories.
                        </p>
                    </div>
                    <div className="page-reference" aria-hidden="true">
                        <span>WORKSPACE</span>
                        <strong>01</strong>
                    </div>
                </section>

                <section className="workspace-grid" id="analysis">
                    <section className="workspace-panel input-panel" aria-labelledby="input-title">
                        <div className="panel-header">
                            <div className="panel-number">01</div>
                            <div className="panel-heading-copy">
                                <p className="panel-kicker">INPUT</p>
                                <h2 id="input-title">Image source</h2>
                                <p>Select an image containing a clearly visible face.</p>
                            </div>
                        </div>

                        <input
                            ref={inputRef}
                            className="file-input"
                            type="file"
                            accept="image/png,image/jpeg,image/webp"
                            onChange={(event) => selectFile(event.target.files?.[0])}
                        />

                        <div
                            className={`upload-area ${dragging ? "drag-active" : ""} ${preview ? "has-image" : ""}`}
                            onDragOver={(event) => {
                                event.preventDefault();
                                setDragging(true);
                            }}
                            onDragLeave={(event) => {
                                if (!event.currentTarget.contains(event.relatedTarget)) setDragging(false);
                            }}
                            onDrop={handleDrop}
                            onClick={() => { if (!preview) openFilePicker(); }}
                            onKeyDown={(event) => {
                                if (!preview && (event.key === "Enter" || event.key === " ")) {
                                    event.preventDefault();
                                    openFilePicker();
                                }
                            }}
                            role={!preview ? "button" : undefined}
                            tabIndex={!preview ? 0 : undefined}
                            aria-label={!preview ? "Choose an image or drop one here" : undefined}
                        >
                            {preview ? (
                                <>
                                    <div className="image-canvas">
                                        <div className="image-visual">
                                            <img src={preview} alt="Selected image for facial expression analysis" />
                                            {result?.faces?.map((face, index) => {
                                                if (!face.bbox) return null;
                                                const box = face.bbox;
                                                return (
                                                    <button
                                                        key={face.faceId}
                                                        type="button"
                                                        className={`face-detection-box ${selectedFaceIndex === index ? "selected" : ""}`}
                                                        style={{
                                                            left: `${box.x_percent}%`,
                                                            top: `${box.y_percent}%`,
                                                            width: `${box.width_percent}%`,
                                                            height: `${box.height_percent}%`
                                                        }}
                                                        onClick={(event) => {
                                                            event.stopPropagation();
                                                            setSelectedFaceIndex(index);
                                                        }}
                                                        title={`Face ${index + 1}: ${face.prediction}`}
                                                        aria-label={`Select face ${index + 1}`}
                                                    >
                                                        <span>{index + 1}</span>
                                                    </button>
                                                );
                                            })}
                                        </div>
                                    </div>
                                    <div className="image-toolbar">
                                        <div className="selected-file">
                                            <FileImage size={17} />
                                            <span title={file.name}>{file.name}</span>
                                            <small>{formatFileSize(file.size)}</small>
                                        </div>
                                        <div className="image-actions">
                                            <button type="button" className="text-button" onClick={(event) => { event.stopPropagation(); openFilePicker(); }}>
                                                Replace
                                            </button>
                                            <button type="button" className="icon-button" onClick={(event) => { event.stopPropagation(); clearImage(); }} aria-label="Remove selected image" title="Remove image">
                                                <X size={16} />
                                            </button>
                                        </div>
                                    </div>
                                </>
                            ) : (
                                <div className="drop-content">
                                    <div className="upload-symbol"><Upload size={22} strokeWidth={1.7} /></div>
                                    <h3>Drop an image to begin</h3>
                                    <p>or select a file from your device</p>
                                    <button type="button" className="browse-button" onClick={(event) => { event.stopPropagation(); openFilePicker(); }}>
                                        <ImagePlus size={16} /> Browse images
                                    </button>
                                    <span className="file-guidance">JPG, PNG or WEBP <span>·</span> Up to 10 MB</span>
                                </div>
                            )}
                        </div>

                        {error && (
                            <div className="error-message" role="alert">
                                <AlertCircle size={17} />
                                <span>{error}</span>
                            </div>
                        )}

                        <label className="privacy-mode-control">
                            <input type="checkbox" checked={privacyMode} onChange={(event) => setPrivacyMode(event.target.checked)} />
                            <span className="privacy-mode-copy">
                                <strong><ShieldCheck size={15}/> Privacy mode {privacyMode ? "on" : "off"}</strong>
                                <small>{privacyMode ? "Process in memory only. This image is not saved to disk or prediction history." : "The uploaded image and face-level results will be stored locally in history. Retention is controlled by the backend setting."}</small>
                            </span>
                        </label>

                        <div className="input-actions">
                            <button className="analyze-button" type="button" disabled={!file || loading} onClick={analyzeImage}>
                                {loading ? <LoaderCircle className="spin" size={17} /> : <Activity size={17} />}
                                {loading ? "Analysing image" : "Run analysis"}
                                {!loading && <ArrowRight size={17} />}
                            </button>
                            {file && (
                                <button className="clear-button" type="button" onClick={clearImage} disabled={loading}>
                                    Clear image
                                </button>
                            )}
                        </div>

                        <p className="storage-note">
                            <span className="note-mark">i</span>
                            {privacyMode ? "Privacy mode is enabled: the server does not save this upload or add it to history." : "Privacy mode is disabled: the upload is stored locally and retained according to the configured retention period."}
                        </p>
                    </section>

                    <section className="workspace-panel output-panel" aria-labelledby="output-title" aria-live="polite">
                        <div className="panel-header">
                            <div className="panel-number">02</div>
                            <div className="panel-heading-copy">
                                <p className="panel-kicker">OUTPUT</p>
                                <h2 id="output-title">Classification result</h2>
                                <p>Prediction scores for the seven expression classes.</p>
                            </div>
                            {result && <span className="complete-label"><Check size={13} /> COMPLETE</span>}
                        </div>

                        <AnimatePresence mode="wait">
                            {!result ? (
                                <motion.div
                                    key="empty"
                                    className={`empty-result ${loading ? "is-loading" : ""}`}
                                    initial={{ opacity: 0 }}
                                    animate={{ opacity: 1 }}
                                    exit={{ opacity: 0 }}
                                >
                                    <div className="empty-result-mark">
                                        {loading ? <LoaderCircle className="spin" size={26} /> : <ScanFace size={29} strokeWidth={1.35} />}
                                    </div>
                                    <h3>{loading ? "Processing image" : "No result available"}</h3>
                                    <p>
                                        {loading
                                            ? "The image is being processed by the ResNet18 classifier."
                                            : "Select an image and run the analysis. The predicted expression and class scores will appear here."}
                                    </p>
                                    <div className="empty-divider" />
                                    <span className="empty-caption">OUTPUT CLASSES</span>
                                    <div className="class-chips">
                                        {expressions.map((item) => <span key={item.id}>{item.name}</span>)}
                                    </div>
                                </motion.div>
                            ) : (
                                <motion.div
                                    key="result"
                                    className="result-content"
                                    initial={{ opacity: 0, y: 5 }}
                                    animate={{ opacity: 1, y: 0 }}
                                    exit={{ opacity: 0 }}
                                >
                                    <div className="face-selection-heading">
                                        <div>
                                            <strong>{result.faceCount} {result.faceCount === 1 ? "face" : "faces"} detected</strong>
                                            <span>Select a face to inspect its individual result.</span>
                                        </div>
                                        <div className="face-selector" role="tablist" aria-label="Detected faces">
                                            {result.faces.map((face, index) => (
                                                <button
                                                    key={face.faceId}
                                                    type="button"
                                                    role="tab"
                                                    aria-selected={selectedFaceIndex === index}
                                                    className={selectedFaceIndex === index ? "face-tab active" : "face-tab"}
                                                    onClick={() => setSelectedFaceIndex(index)}
                                                >
                                                    Face {index + 1}
                                                </button>
                                            ))}
                                        </div>
                                    </div>

                                    <div className="prediction-summary">
                                        <div>
                                            <span className="result-label">PREDICTED EXPRESSION · FACE {activeFace?.faceId ?? 1}</span>
                                            <h3>{highestExpression?.name || activeFace?.prediction}</h3>
                                            <p>Highest scoring class for this detected face</p>
                                        </div>
                                        <div className="score-block">
                                            <strong>{(activeFace?.confidence ?? 0).toFixed(2)}<span>%</span></strong>
                                            <small>{activeFace?.calibration?.available ? "CALIBRATED SCORE" : "RAW SOFTMAX SCORE"}</small>
                                        </div>
                                    </div>

                                    {activeFace?.uncertainty && (
                                        <section className={`uncertainty-panel uncertainty-${activeFace.uncertainty.level || "moderate"}`} aria-label="Prediction uncertainty diagnostics">
                                            <div className="uncertainty-heading">
                                                <div><span className="panel-kicker">PREDICTION RELIABILITY</span><h3>{activeFace.uncertainty.label || "Uncertainty diagnostics"}</h3></div>
                                                <span className="uncertainty-state">{activeFace.calibration?.available ? "CALIBRATED OUTPUT" : "UNCALIBRATED OUTPUT"}</span>
                                            </div>
                                            <div className="uncertainty-metrics">
                                                <div><span>Top-two margin</span><strong>{Number(activeFace.uncertainty.top_two_margin_pct || 0).toFixed(1)}%</strong></div>
                                                <div><span>Normalised entropy</span><strong>{Number(activeFace.uncertainty.normalized_entropy_pct || 0).toFixed(1)}%</strong></div>
                                            </div>
                                            <p>{activeFace.uncertainty.method || "These are model-score diagnostics, not a probability that the prediction is wrong."}</p>
                                        </section>
                                    )}

                                    {activeFace?.quality && (
                                        <section className="face-quality-panel" aria-label="Face image quality assessment">
                                            <div className="quality-panel-heading">
                                                <div>
                                                    <span className="panel-kicker">INPUT QUALITY</span>
                                                    <h3>Face quality assessment</h3>
                                                </div>
                                                <div className={`quality-score-badge ${String(activeFace.quality.status || "").toLowerCase()}`}>
                                                    <strong>{Number(activeFace.quality.score).toFixed(0)}</strong><span>/ 100</span>
                                                    <small>{activeFace.quality.status}</small>
                                                </div>
                                            </div>
                                            <div className="quality-measures">
                                                <div><span>Brightness</span><strong>{Number(activeFace.quality.brightness).toFixed(1)} / 255</strong></div>
                                                <div><span>Sharpness</span><strong>{Number(activeFace.quality.sharpness).toFixed(1)}</strong></div>
                                                <div><span>Face size</span><strong>{activeFace.quality.face_width_px} × {activeFace.quality.face_height_px} px</strong></div>
                                            </div>
                                            {(activeFace.quality.warnings || []).length > 0 ? (
                                                <div className="quality-warning-list">
                                                    {(activeFace.quality.warnings || []).map((warning, index) => <p key={`${index}-${warning}`}><AlertCircle size={13}/>{warning}</p>)}
                                                </div>
                                            ) : (
                                                <p className="quality-good-note"><Check size={13}/> No quality issues detected by the basic checks.</p>
                                            )}
                                            <p className="quality-method-note">Heuristic image-quality indicator based on sharpness, lighting and detected face size. It is not a validated measure of facial-image quality.</p>
                                        </section>
                                    )}

                                    <div className="distribution-heading">
                                        <div>
                                            <h3>Class distribution</h3>
                                            <p>Scores are shown in descending order.</p>
                                        </div>
                                        <span>7 CLASSES</span>
                                    </div>

                                    <div className="probability-list">
                                        {sortedValues.map((item, index) => (
                                            <div className={`probability-row ${index === 0 ? "top-class" : ""}`} key={item.id}>
                                                <div className="probability-label">
                                                    <span className="rank-number">{String(index + 1).padStart(2, "0")}</span>
                                                    <span className="class-name">{item.name}</span>
                                                    <strong>{item.value.toFixed(2)}%</strong>
                                                </div>
                                                <div className="progress-track">
                                                    <motion.div
                                                        className="progress-fill"
                                                        initial={{ width: 0 }}
                                                        animate={{ width: `${Math.max(0, Math.min(item.value, 100))}%` }}
                                                        transition={{ duration: 0.45, delay: index * 0.035 }}
                                                    />
                                                </div>
                                            </div>
                                        ))}
                                    </div>

                                    <section className="gradcam-section" aria-label="Grad-CAM explanation">
                                        <div className="gradcam-heading">
                                            <div>
                                                <h3>Model attention visualisation</h3>
                                                <p>Grad-CAM highlights image regions that contributed to this classification.</p>
                                            </div>
                                            <span>EXPLAINABILITY</span>
                                        </div>
                                        <div className="gradcam-grid">
                                            <figure>
                                                {activeFace?.faceCropImage ? (
                                                    <img src={activeFace.faceCropImage} alt={`Cropped face ${activeFace.faceId}`} />
                                                ) : <div className="gradcam-placeholder">Face crop unavailable</div>}
                                                <figcaption>Detected face crop</figcaption>
                                            </figure>
                                            <figure>
                                                {activeFace?.gradcamImage ? (
                                                    <img src={activeFace.gradcamImage} alt={`Grad-CAM heatmap for face ${activeFace.faceId}`} />
                                                ) : <div className="gradcam-placeholder">Grad-CAM unavailable</div>}
                                                <figcaption>Grad-CAM overlay</figcaption>
                                            </figure>
                                        </div>
                                        <p className="gradcam-note">This is a model explanation map, not a facial landmark map or proof of emotion.</p>
                                    </section>

                                    <div className="result-meta">
                                        {result.inferenceTime !== null && (
                                            <div><span>TOTAL ANALYSIS</span><strong>{result.inferenceTime.toFixed(1)} ms</strong></div>
                                        )}
                                        {activeFace?.inferenceTime !== null && activeFace?.inferenceTime !== undefined && (
                                            <div><span>FACE CLASSIFICATION + CAM</span><strong>{activeFace.inferenceTime.toFixed(1)} ms</strong></div>
                                        )}
                                        {result.device && (
                                            <div><span>DEVICE</span><strong>{result.device.toUpperCase()}</strong></div>
                                        )}
                                        <div><span>FACES</span><strong>{result.faceCount}</strong></div>
                                        <div><span>STATUS</span><strong>{result.stored ? "Stored and analysed" : result.privacyMode ? "Private · not stored" : "Analysis complete"}</strong></div>
                                        {result.historyId && <div><span>HISTORY RECORD</span><strong>#{result.historyId}</strong></div>}
                                    </div>
                                </motion.div>
                            )}
                        </AnimatePresence>
                    </section>
                </section>

                <section className="model-section" id="model">
                    <div className="model-section-heading">
                        <div>
                            <p className="panel-kicker">SYSTEM INFORMATION</p>
                            <h2>Model configuration</h2>
                        </div>
                        <span className="model-section-note">CURRENT CHECKPOINT</span>
                    </div>
                    <div className="model-facts">
                        <div className="model-fact">
                            <span>ARCHITECTURE</span>
                            <strong><Cpu size={15} /> ResNet18 V2</strong>
                        </div>
                        <div className="model-fact">
                            <span>CHECKPOINT</span>
                            <strong>Best validation · Epoch 19</strong>
                        </div>
                        <div className="model-fact">
                            <span>OUTPUT CLASSES</span>
                            <strong>7 expression categories</strong>
                        </div>
                        <div className="model-fact">
                            <span>INPUT PIPELINE</span>
                            <strong>224 × 224 · RGB</strong>
                        </div>
                    </div>
                </section>
                </>}

                {activeView === "evaluation" && (
                    <section className="feature-page" aria-labelledby="evaluation-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> MODEL VALIDATION <span className="eyebrow-divider">/</span> INDEPENDENT TEST</div>
                                <h1 id="evaluation-title">Model evaluation</h1>
                                <p className="page-description">Recorded performance of the current ResNet18 V2 checkpoint on the independent test split.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>REPORT</span><strong>02</strong></div>
                        </div>

                        {evaluationLoading && <div className="feature-message"><LoaderCircle className="spin" size={19} /> Loading evaluation metrics…</div>}
                        {evaluationError && <div className="error-message" role="alert"><AlertCircle size={17}/><span>{evaluationError}</span><button type="button" className="text-button" onClick={() => { evaluationRequestedRef.current = false; void openEvaluation(); }}>Retry</button></div>}

                        {evaluation && <>
                            <div className="evaluation-meta-line">
                                <span><strong>{evaluation.model}</strong> · Epoch {evaluation.checkpoint_epoch}</span>
                                <span>{Number(evaluation.sample_count).toLocaleString()} test images · {evaluation.evaluation_split}</span>
                            </div>
                            <div className="evaluation-metrics-grid">
                                {[
                                    { label: "Accuracy", value: evaluation.accuracy, note: "Correct predictions" },
                                    { label: "Macro precision", value: evaluation.macro_precision, note: "Average class precision" },
                                    { label: "Macro recall", value: evaluation.macro_recall, note: "Average class recall" },
                                    { label: "Macro F1", value: evaluation.macro_f1, note: "Balanced class score" },
                                ].map((metric) => (
                                    <article className="evaluation-metric-card" key={metric.label}>
                                        <span>{metric.label}</span>
                                        <strong>{Number(metric.value).toFixed(2)}<small>%</small></strong>
                                        <p>{metric.note}</p>
                                    </article>
                                ))}
                            </div>
                            <div className="evaluation-layout">
                                <section className="workspace-panel evaluation-table-panel">
                                    <div className="panel-heading-copy">
                                        <p className="panel-kicker">PER-CLASS BREAKDOWN</p>
                                        <h2>Classification metrics</h2>
                                        <p>Precision, recall and F1 for each expression class.</p>
                                    </div>
                                    <div className="evaluation-table-wrap">
                                        <table className="evaluation-table">
                                            <thead><tr><th>Class</th><th>Precision</th><th>Recall</th><th>F1-score</th><th>Support</th></tr></thead>
                                            <tbody>
                                                {(evaluation.classes || []).map((item) => (
                                                    <tr key={item.name}>
                                                        <td className="class-cell">{item.name}</td>
                                                        <td>{Number(item.precision).toFixed(2)}%</td>
                                                        <td>{Number(item.recall).toFixed(2)}%</td>
                                                        <td><span className="table-f1">{Number(item.f1).toFixed(2)}%</span></td>
                                                        <td>{Number(item.support).toLocaleString()}</td>
                                                    </tr>
                                                ))}
                                            </tbody>
                                        </table>
                                    </div>
                                </section>
                                <section className="workspace-panel class-performance-panel">
                                    <div className="panel-heading-copy">
                                        <p className="panel-kicker">CLASS COMPARISON</p>
                                        <h2>F1-score by expression</h2>
                                        <p>Higher values indicate a better precision–recall balance.</p>
                                    </div>
                                    <div className="class-performance-list">
                                        {(evaluation.classes || []).map((item) => (
                                            <div className="class-performance-row" key={item.name}>
                                                <div><span>{item.name}</span><strong>{Number(item.f1).toFixed(1)}%</strong></div>
                                                <div className="progress-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(item.f1)))}%` }} /></div>
                                            </div>
                                        ))}
                                    </div>
                                    <div className="loss-stat"><span>Test loss</span><strong>{Number(evaluation.loss).toFixed(4)}</strong></div>
                                </section>
                            </div>
                            <div className="evaluation-disclaimer"><ShieldCheck size={17}/><p>{evaluation.metric_note} Do not interpret these as live webcam metrics.</p></div>
                        </>}
                    </section>
                )}

                {activeView === "calibration" && (
                    <section className="feature-page" aria-labelledby="calibration-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> PROBABILITY QUALITY <span className="eyebrow-divider">/</span> UNCERTAINTY</div>
                                <h1 id="calibration-title">Confidence calibration</h1>
                                <p className="page-description">Temperature scaling adjusts the sharpness of model scores using a separate labelled calibration set. It does not retrain the ResNet18 weights.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>RELIABILITY</span><strong>07</strong></div>
                        </div>
                        {calibrationLoading && <div className="feature-message"><LoaderCircle className="spin" size={18}/> Loading calibration metadata…</div>}
                        {calibrationError && <div className="error-message" role="alert"><AlertCircle size={16}/>{calibrationError}</div>}
                        {calibrationData && !calibrationLoading && (
                            calibrationData.available ? (
                                <>
                                    <div className="history-summary-grid calibration-summary-grid">
                                        <div className="history-summary-card"><span>STATUS</span><strong>Calibrated</strong></div>
                                        <div className="history-summary-card"><span>TEMPERATURE</span><strong>{Number(calibrationData.temperature).toFixed(4)}</strong></div>
                                        <div className="history-summary-card"><span>HELD-OUT SAMPLES</span><strong>{Number(calibrationData.evaluation_sample_count || calibrationData.sample_count || 0).toLocaleString()}</strong></div>
                                    </div>
                                    <div className="workspace-panel calibration-panel">
                                        <div className="panel-heading-copy"><p className="panel-kicker">BEFORE / AFTER</p><h2>Calibration diagnostics</h2><p>Lower ECE and negative log-likelihood generally indicate better probability calibration on this held-out set.</p></div>
                                        <div className="calibration-metric-grid">
                                            <div><span>ECE before</span><strong>{Number(calibrationData.ece_before).toFixed(4)}</strong></div>
                                            <div><span>ECE after</span><strong>{Number(calibrationData.ece_after).toFixed(4)}</strong></div>
                                            <div><span>NLL before</span><strong>{Number(calibrationData.nll_before).toFixed(4)}</strong></div>
                                            <div><span>NLL after</span><strong>{Number(calibrationData.nll_after).toFixed(4)}</strong></div>
                                            <div><span>Accuracy before</span><strong>{Number(calibrationData.accuracy_before).toFixed(2)}%</strong></div>
                                            <div><span>Accuracy after</span><strong>{Number(calibrationData.accuracy_after).toFixed(2)}%</strong></div>
                                        </div>
                                        <div className="reliability-section">
                                            <h3>Reliability bins after calibration</h3>
                                            <p>Each bar compares average predicted confidence with observed accuracy for that confidence band.</p>
                                            <div className="reliability-legend"><span><i className="reliability-confidence-key"/> Mean confidence</span><span><i className="reliability-accuracy-key"/> Observed accuracy</span></div>
                                            <div className="reliability-bin-list">
                                                {(calibrationData.reliability_after || []).filter((bin) => Number(bin.count) > 0).map((bin, index) => (
                                                    <div className="reliability-bin" key={`${bin.bin_lower}-${index}`}>
                                                        <span>{Math.round(Number(bin.bin_lower) * 100)}–{Math.round(Number(bin.bin_upper) * 100)}%</span>
                                                        <div className="reliability-track"><span className="reliability-confidence-bar" style={{ width: `${Math.max(0, Math.min(100, Number(bin.mean_confidence) * 100))}%` }}/><i className="reliability-accuracy-marker" style={{ left: `${Math.max(0, Math.min(100, Number(bin.accuracy) * 100))}%` }}/></div>
                                                        <small>{Number(bin.count).toLocaleString()} samples</small>
                                                    </div>
                                                ))}
                                                {!(calibrationData.reliability_after || []).some((bin) => Number(bin.count) > 0) && <span className="calibration-help">No populated reliability bins are available.</span>}
                                            </div>
                                        </div>
                                        <div className="calibration-meta"><span>Dataset: <strong>{calibrationData.calibration_dataset}</strong></span><span>Fit samples: <strong>{Number(calibrationData.fit_sample_count || 0).toLocaleString()}</strong></span><span>Created: <strong>{calibrationData.generated_at ? new Date(calibrationData.generated_at).toLocaleString() : "—"}</strong></span></div>
                                    </div>
                                    <div className="evaluation-disclaimer"><ShieldCheck size={16}/><span>Temperature scaling uses a separate labelled calibration set. Calibration scores describe the model's probability reliability on comparable data; they do not prove that an individual expression label is correct.</span></div>
                                </>
                            ) : (
                                <section className="workspace-panel calibration-empty">
                                    <div className="empty-result-mark"><Activity size={26}/></div>
                                    <p className="panel-kicker">NOT YET CALIBRATED</p>
                                    <h2>Prepare a separate calibration split</h2>
                                    <p>{calibrationData.message || "No fitted calibration report is installed."} Do not fit temperature on the training data or reuse the independent test set for calibration. Create a labelled dataset that was not used to train or select this checkpoint.</p>
                                    <pre><code>Dataset/calibration/{"<class-name>"}/image.jpg</code></pre>
                                    <pre><code>python experiments\calibrate_temperature.py --data-dir Dataset/calibration</code></pre>
                                    <p className="calibration-help">The script applies the same MediaPipe face-detection and context-crop path, fits one temperature parameter, and records ECE and negative log-likelihood before and after calibration. Until then, predictions are explicitly labelled as raw softmax scores.</p>
                                </section>
                            )
                        )}
                        <section className="workspace-panel calibration-explanation">
                            <div className="panel-heading-copy"><p className="panel-kicker">UNCERTAINTY DIAGNOSTICS</p><h2>How to read the prediction warning</h2></div>
                            <div className="uncertainty-guide-grid">
                                <div><strong>Top-two margin</strong><p>Difference between the highest and second-highest class scores. A smaller gap means the leading class is less clearly separated.</p></div>
                                <div><strong>Normalised entropy</strong><p>Summarises how spread the seven scores are. Higher entropy indicates a more distributed prediction.</p></div>
                                <div><strong>Uncertainty level</strong><p>A transparent heuristic using the two diagnostics above. It is a warning category, not a calibrated probability of error.</p></div>
                            </div>
                        </section>
                    </section>
                )}

                {activeView === "history" && (
                    <section className="feature-page" aria-labelledby="history-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> STORED ANALYSES <span className="eyebrow-divider">/</span> PREDICTION RECORDS</div>
                                <h1 id="history-title">Prediction history</h1>
                                <p className="page-description">Review previous image analyses, face-level predictions and quality checks. Webcam frames are not included.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>LOG</span><strong>04</strong></div>
                        </div>

                        <div className="history-toolbar">
                            <div className="history-search-wrap">
                                <input className="history-search" type="search" value={historyQuery} onChange={(event) => setHistoryQuery(event.target.value)} placeholder="Search by filename or expression" aria-label="Search prediction history" />
                            </div>
                            <div className="history-actions">
                                <button className="secondary-action" type="button" onClick={loadHistory} disabled={historyLoading}><RefreshCw size={14}/> Refresh</button>
                                <button className="danger-action" type="button" onClick={clearHistory} disabled={!historyData.total || historyLoading}><Trash2 size={14}/> Clear history</button>
                            </div>
                        </div>

                        <div className="history-summary-grid">
                            <div className="history-summary-card"><span>SAVED IMAGE ANALYSES</span><strong>{historyData.total.toLocaleString()}</strong></div>
                            <div className="history-summary-card"><span>VISIBLE RECORDS</span><strong>{historyData.items.length.toLocaleString()}</strong></div>
                            <div className="history-summary-card"><span>AUTO-RETENTION</span><strong>{historyData.retentionDays > 0 ? `${historyData.retentionDays} days` : "Disabled"}</strong></div>
                        </div>

                        {historyLoading && <div className="feature-message"><LoaderCircle className="spin" size={18}/> Loading prediction history…</div>}
                        {historyError && <div className="error-message" role="alert"><AlertCircle size={16}/>{historyError}</div>}
                        {!historyLoading && !historyError && historyData.items.length === 0 && (
                            <div className="workspace-panel history-empty"><HistoryIcon size={30}/><strong>No prediction history yet</strong><span>Successful image analyses will appear here. Live webcam frames are intentionally excluded.</span></div>
                        )}
                        {!historyLoading && historyData.items.length > 0 && (() => {
                            const query = historyQuery.trim().toLowerCase();
                            const visible = historyData.items.filter((entry) => !query || entry.filename.toLowerCase().includes(query) || entry.faces.some((face) => String(face.prediction || "").includes(query)));
                            return visible.length ? <div className="history-list">
                                {visible.map((entry) => (
                                    <article className="history-card" key={entry.id}>
                                        <ProtectedHistoryImage entryId={entry.id} apiKey={apiKey} filename={entry.filename} />
                                        <div className="history-main">
                                            <div className="history-card-heading">
                                                <div><h2>{entry.filename}</h2><p>{new Date(entry.created_at).toLocaleString()}</p></div>
                                                <button className="icon-danger-button" type="button" onClick={() => deleteHistoryEntry(entry.id)} aria-label={`Delete ${entry.filename}`} title="Delete record and stored image"><Trash2 size={15}/></button>
                                            </div>
                                            <div className="history-meta-row">
                                                <span><strong>{entry.face_count}</strong> {entry.face_count === 1 ? "face" : "faces"}</span>
                                                <span><strong>{Number(entry.inference_time_ms).toFixed(0)} ms</strong> inference</span>
                                                <span><strong>{String(entry.device || "cpu").toUpperCase()}</strong></span>
                                            </div>
                                            <div className="history-face-predictions">
                                                {entry.faces.map((face) => (
                                                    <div className="history-face-chip" key={`${entry.id}-${face.face_id}`}>
                                                        <span>Face {face.face_id}</span>
                                                        <strong>{expressions.find((item) => item.id === face.prediction)?.name || face.prediction}</strong>
                                                        <small>{Number(face.confidence).toFixed(1)}%</small>
                                                        <i className={`quality-dot ${String(face.quality?.status || "").toLowerCase()}`} />
                                                    </div>
                                                ))}
                                            </div>
                                        </div>
                                    </article>
                                ))}
                                {!visible.length && <div className="feature-message">No history records match this search.</div>}
                            </div> : <div className="feature-message">No history records match this search.</div>;
                        })()}
                        <p className="history-footnote">Privacy-mode analyses are never listed here. Saved images are automatically removed after the configured retention period; deleting a record also removes its stored image and duplicate-upload registry entry.</p>
                    </section>
                )}

                {activeView === "distribution" && (
                    <section className="feature-page" aria-labelledby="distribution-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> PREDICTION ANALYTICS <span className="eyebrow-divider">/</span> CLASS FREQUENCY</div>
                                <h1 id="distribution-title">Expression distribution</h1>
                                <p className="page-description">Explore the distribution of predicted labels in saved image analyses and compare it with the recorded test-set class support.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>DATA</span><strong>05</strong></div>
                        </div>

                        <div className="distribution-toolbar">
                            <span>History period</span>
                            <div className="period-switch" role="group" aria-label="Select analytics period">
                                {[{ id: "all", label: "All time" }, { id: "7d", label: "7 days" }, { id: "30d", label: "30 days" }].map((item) => (
                                    <button type="button" key={item.id} className={distributionPeriod === item.id ? "selected" : ""} onClick={() => loadDistribution(item.id)}>{item.label}</button>
                                ))}
                            </div>
                        </div>
                        {distributionLoading && <div className="feature-message"><LoaderCircle className="spin" size={18}/> Calculating expression distribution…</div>}
                        {distributionError && <div className="error-message" role="alert"><AlertCircle size={16}/>{distributionError}</div>}
                        {distribution && !distributionLoading && <>
                            <div className="history-summary-grid distribution-summary-grid">
                                <div className="history-summary-card"><span>IMAGE ANALYSES</span><strong>{Number(distribution.total_images).toLocaleString()}</strong></div>
                                <div className="history-summary-card"><span>FACE PREDICTIONS</span><strong>{Number(distribution.total_face_predictions).toLocaleString()}</strong></div>
                                <div className="history-summary-card"><span>AVERAGE FACES / IMAGE</span><strong>{Number(distribution.average_faces_per_image).toFixed(2)}</strong></div>
                            </div>
                            <div className="distribution-layout">
                                <section className="workspace-panel distribution-panel">
                                    <div className="panel-heading-copy"><p className="panel-kicker">USER ANALYSIS LOG</p><h2>Predicted expression counts</h2><p>Counts each detected face once. Percentages are relative to saved face predictions.</p></div>
                                    {Number(distribution.total_face_predictions) > 0 ? <div className="distribution-bars">
                                        {(distribution.predictions || []).map((item) => (
                                            <div className="distribution-row" key={item.name}>
                                                <div><span>{expressions.find((exp) => exp.id === item.name)?.name || item.name}</span><strong>{Number(item.count).toLocaleString()} <small>· {Number(item.percentage).toFixed(1)}%</small></strong></div>
                                                <div className="distribution-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(item.percentage)))}%` }}/></div>
                                            </div>
                                        ))}
                                    </div> : <div className="distribution-empty">No saved image predictions for this period. Analyse images to populate this chart.</div>}
                                </section>
                                <section className="workspace-panel distribution-panel">
                                    <div className="panel-heading-copy"><p className="panel-kicker">RECORDED DATASET</p><h2>Independent test-set support</h2><p>Ground-truth class counts from the test evaluation metadata.</p></div>
                                    <div className="distribution-bars reference-bars">
                                        {(distribution.reference_test_distribution || []).map((item) => (
                                            <div className="distribution-row" key={item.name}>
                                                <div><span>{expressions.find((exp) => exp.id === item.name)?.name || item.name}</span><strong>{Number(item.count).toLocaleString()} <small>· {Number(item.percentage).toFixed(1)}%</small></strong></div>
                                                <div className="distribution-track"><span style={{ width: `${Math.max(0, Math.min(100, Number(item.percentage)))}%` }}/></div>
                                            </div>
                                        ))}
                                    </div>
                                    <div className="reference-total">Reference samples <strong>{Number(distribution.reference_test_sample_count).toLocaleString()}</strong></div>
                                </section>
                            </div>
                            <section className="workspace-panel trend-panel">
                                <div className="panel-heading-copy"><p className="panel-kicker">RECENT ACTIVITY</p><h2>Daily face predictions</h2><p>Number of saved face predictions per day, from the local history database.</p></div>
                                <div className="daily-chart" role="img" aria-label="Daily number of saved face predictions for the selected period">
                                    {(distribution.daily || []).map((item) => {
                                        const maxCount = Math.max(1, ...(distribution.daily || []).map((day) => Number(day.count) || 0));
                                        return <div className="daily-chart-column" key={item.date} title={`${item.date}: ${item.count} face predictions`}><span style={{ height: `${Math.max(2, Number(item.count) / maxCount * 100)}%` }}/><small>{item.date.slice(5)}</small></div>;
                                    })}
                                </div>
                            </section>
                        </>}
                        <p className="evaluation-disclaimer"><ShieldCheck size={16}/><span>{distribution?.note || "Predicted-label frequency is not a measure of emotion prevalence in a population. Webcam frames are excluded."}</span></p>
                    </section>
                )}

                {activeView === "ablation" && (
                    <section className="feature-page" aria-labelledby="ablation-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> RESEARCH WORKSPACE <span className="eyebrow-divider">/</span> CONTROLLED COMPARISON</div>
                                <h1 id="ablation-title">Ablation study</h1>
                                <p className="page-description">Compare image-input pipelines using the same frozen ResNet18 V2 checkpoint.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>TEST</span><strong>06</strong></div>
                        </div>
                        <div className="ablation-toolbar">
                            <p>Study type: <strong>Inference pipeline ablation</strong> · Model weights remain unchanged.</p>
                            <button className="secondary-action" type="button" onClick={() => { setAblationReload((value) => value + 1); void openAblation(); }} disabled={ablationLoading}><RefreshCw size={14}/> Refresh results</button>
                        </div>
                        {ablationLoading && <div className="feature-message"><LoaderCircle className="spin" size={18}/> Loading experiment results…</div>}
                        {ablationError && <div className="error-message" role="alert"><AlertCircle size={16}/>{ablationError}</div>}
                        {ablationData && !ablationData.available && !ablationLoading && (
                            <section className="workspace-panel ablation-empty">
                                <FlaskConical size={31}/>
                                <h2>No measured ablation results yet</h2>
                                <p>Run the experiment from the project root. It evaluates the full image, tight face crop and face crop with context using the same checkpoint and labelled dataset.</p>
                                <code>python experiments/run_pipeline_ablation.py --data-dir Dataset/test</code>
                                <button className="secondary-action" type="button" onClick={() => { setAblationReload((value) => value + 1); void openAblation(); }}><RefreshCw size={14}/> Check for results</button>
                            </section>
                        )}
                        {ablationData?.available && !ablationLoading && <>
                            <div className="evaluation-meta-line"><span><strong>{ablationData.study_type}</strong> · {ablationData.checkpoint || "ResNet18 V2"}</span><span>{ablationData.generated_at ? new Date(ablationData.generated_at).toLocaleString() : "Experiment report"}</span></div>
                            <div className="history-summary-grid">
                                <div className="history-summary-card"><span>DATASET SAMPLES</span><strong>{Number(ablationData.sample_count).toLocaleString()}</strong></div>
                                <div className="history-summary-card"><span>FACES DETECTED</span><strong>{Number(ablationData.detected_count).toLocaleString()}</strong></div>
                                <div className="history-summary-card"><span>DETECTION COVERAGE</span><strong>{Number(ablationData.detection_coverage).toFixed(1)}%</strong></div>
                            </div>
                            <section className="workspace-panel ablation-results-panel">
                                <div className="ablation-results-heading">
                                    <div className="panel-heading-copy"><p className="panel-kicker">MEASURED COMPARISON</p><h2>Input pipeline metrics</h2><p>Each variant is evaluated against the same ground-truth labels. The detected-subset baseline makes crop comparisons sample-matched.</p></div>
                                    <button className="secondary-action ablation-download" type="button" onClick={downloadAblationCsv}>Download CSV</button>
                                </div>
                                <div className="evaluation-table-wrap">
                                    <table className="evaluation-table">
                                        <thead><tr><th>Variant</th><th>Samples</th><th>Accuracy</th><th>Macro P</th><th>Macro R</th><th>Macro F1</th><th>Avg. model time</th></tr></thead>
                                        <tbody>{(ablationData.variants || []).map((variant) => (
                                            <tr key={variant.id}><td className="class-cell">{variant.name}</td><td>{Number(variant.sample_count).toLocaleString()}</td><td>{Number(variant.metrics.accuracy).toFixed(2)}%</td><td>{Number(variant.metrics.macro_precision).toFixed(2)}%</td><td>{Number(variant.metrics.macro_recall).toFixed(2)}%</td><td><span className="table-f1">{Number(variant.metrics.macro_f1).toFixed(2)}%</span></td><td>{Number(variant.average_inference_ms).toFixed(1)} ms</td></tr>
                                        ))}</tbody>
                                    </table>
                                </div>
                            </section>
                            <div className="evaluation-disclaimer"><ShieldCheck size={16}/><span>{ablationData.method_note} {ablationData.caveat}</span></div>
                        </>}
                    </section>
                )}

                {activeView === "webcam" && (
                    <section className="feature-page webcam-page" aria-labelledby="webcam-title">
                        <div className="page-intro feature-intro">
                            <div>
                                <div className="eyebrow"><span /> LIVE INFERENCE <span className="eyebrow-divider">/</span> CAMERA</div>
                                <h1 id="webcam-title">Live webcam analysis</h1>
                                <p className="page-description">Analyse camera frames locally through your running FaceSense API. Frames are not saved to the upload history.</p>
                            </div>
                            <div className="page-reference" aria-hidden="true"><span>LIVE</span><strong>03</strong></div>
                        </div>

                        <div className="webcam-layout">
                            <section className="workspace-panel webcam-panel">
                                <div className="webcam-preview-wrap">
                                    <video ref={videoRef} className="webcam-video" autoPlay muted playsInline />
                                    {!webcamActive && <div className="webcam-placeholder"><Camera size={32}/><strong>Camera is stopped</strong><span>Start the camera to analyse live frames.</span></div>}
                                    <div className="webcam-overlay" aria-hidden="true">
                                        {webcamFaces.map((face) => face.bbox && (
                                            <div className="webcam-face-box" key={face.faceId} style={{
                                                left: `${face.bbox.x_percent}%`, top: `${face.bbox.y_percent}%`,
                                                width: `${face.bbox.width_percent}%`, height: `${face.bbox.height_percent}%`
                                            }}>
                                                <span>#{face.faceId} · {face.prediction}</span>
                                            </div>
                                        ))}
                                    </div>
                                    <canvas ref={canvasRef} className="webcam-canvas" />
                                    {webcamActive && <span className="live-indicator"><i/> LIVE</span>}
                                </div>
                                <div className="webcam-controls">
                                    {!webcamActive ? (
                                        <button className="analyze-button" type="button" onClick={startWebcam} disabled={webcamStarting}>
                                            {webcamStarting ? <LoaderCircle className="spin" size={17}/> : <Camera size={17}/>} {webcamStarting ? "Starting camera…" : "Start camera"}
                                        </button>
                                    ) : (
                                        <button className="stop-camera-button" type="button" onClick={stopWebcam}><CameraOff size={17}/> Stop camera</button>
                                    )}
                                    <span className="webcam-privacy"><ShieldCheck size={14}/> Frames are analysed but not stored.</span>
                                </div>
                                {webcamError && <div className="error-message" role="alert"><AlertCircle size={17}/><span>{webcamError}</span></div>}
                            </section>

                            <section className="workspace-panel webcam-results-panel" aria-live="polite">
                                <div className="panel-heading-copy">
                                    <p className="panel-kicker">CURRENT FRAME</p>
                                    <h2>Detected faces</h2>
                                    <p>{webcamUpdated ? `Last update ${webcamUpdated.toLocaleTimeString()}` : "Results will appear after the first camera frame is analysed."}</p>
                                </div>
                                <div className="webcam-stats">
                                    <div><span>FACES</span><strong>{webcamFaces.length}</strong></div>
                                    <div><span>FRAME TIME</span><strong>{webcamLatency === null ? "—" : `${webcamLatency.toFixed(0)} ms`}</strong></div>
                                </div>
                                {webcamFaces.length ? (
                                    <div className="webcam-face-list">
                                        {webcamFaces.map((face) => (
                                            <article className="webcam-face-result" key={face.faceId}>
                                                <div className="webcam-face-result-top"><strong>Face {face.faceId}</strong><span>{face.confidence.toFixed(1)}% score</span></div>
                                                <h3>{expressions.find((item) => item.id === face.prediction)?.name || face.prediction}</h3>
                                                {face.uncertainty && <p className={`webcam-uncertainty webcam-uncertainty-${face.uncertainty.level || "moderate"}`}>{face.uncertainty.label} · margin {Number(face.uncertainty.top_two_margin_pct || 0).toFixed(1)}%</p>}
                                                <div className="quality-inline"><span className={`quality-dot ${String(face.quality?.status || "").toLowerCase()}`}/><span>Image quality: {face.quality?.status || "Not assessed"}</span><strong>{face.quality?.score ?? "—"}/100</strong></div>
                                                {(face.quality?.warnings || []).length > 0 && <p className="webcam-quality-warning">{face.quality.warnings[0]}</p>}
                                            </article>
                                        ))}
                                    </div>
                                ) : (
                                    <div className="webcam-empty-state"><ScanFace size={27}/><strong>{webcamActive ? "No face detected in the latest frame" : "Waiting for camera"}</strong><span>{webcamActive ? "Face the camera and improve lighting if needed." : "Start the camera to begin live analysis."}</span></div>
                                )}
                            </section>
                        </div>
                        <p className="webcam-footnote">Live webcam predictions are frame-by-frame model outputs. They are not continuous tracking, identity recognition or a measurement of a person's internal emotional state. Camera access requires localhost or HTTPS.</p>
                    </section>
                )}

                <footer className="page-footer">
                    <span>EXPRESSION LAB</span>
                    <span>Facial Expression Recognition System</span>
                    <span>ResNet18 V2</span>
                </footer>
            </main>
        </div>
    );
}

export default App;
