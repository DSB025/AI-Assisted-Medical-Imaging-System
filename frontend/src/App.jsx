
import { useEffect, useState } from "react";
import {
  Activity,
  Upload,
  FileImage,
  Brain,
  ScanSearch,
  AlertCircle,
  CheckCircle2,
  LoaderCircle,
  RefreshCw,
  ShieldCheck,
  HeartPulse,
  History,
  Trash2,
  Clock3,
  Eye,
  X,
} from "lucide-react";
import "./App.css";

const API_URL = "http://127.0.0.1:8000";

function readFileAsDataURL(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();

    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(new Error("Unable to read the image."));

    reader.readAsDataURL(file);
  });
}

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const [history, setHistory] = useState([]);
  const [selectedHistoryId, setSelectedHistoryId] = useState(null);

  useEffect(() => {
    if (!file) {
      setPreview("");
      return;
    }

    const objectUrl = URL.createObjectURL(file);
    setPreview(objectUrl);

    return () => URL.revokeObjectURL(objectUrl);
  }, [file]);

  const handleFileChange = (event) => {
    const selectedFile = event.target.files?.[0];

    setResult(null);
    setSelectedHistoryId(null);
    setError("");

    if (!selectedFile) return;

    const allowedTypes = ["image/jpeg", "image/png"];

    if (!allowedTypes.includes(selectedFile.type)) {
      setFile(null);
      setError("Please upload a JPG or PNG image.");
      event.target.value = "";
      return;
    }

    if (selectedFile.size > 10 * 1024 * 1024) {
      setFile(null);
      setError("File size must be less than 10 MB.");
      event.target.value = "";
      return;
    }

    setFile(selectedFile);
  };

  const analyzeImage = async () => {
    if (!file) {
      setError("Please select a chest X-ray image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);
    setSelectedHistoryId(null);

    try {
      const formData = new FormData();
      formData.append("file", file);

      const response = await fetch(`${API_URL}/analyze`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Analysis failed. Please try again.");
      }

      if (data.status !== "success" || !data.prediction) {
        throw new Error("The server returned an unexpected response.");
      }

      const imageDataUrl = await readFileAsDataURL(file);

      const historyEntry = {
        id: crypto.randomUUID(),
        filename: file.name,
        imageDataUrl,
        prediction: data.prediction,
        gradcam_image: data.gradcam_image || null,
        createdAt: new Date().toISOString(),
      };

      setResult(historyEntry);
      setSelectedHistoryId(historyEntry.id);

      setHistory((previousHistory) => [
        historyEntry,
        ...previousHistory,
      ]);
    } catch (err) {
      setError(
        err.message ||
          "Unable to connect to the backend. Check that FastAPI is running."
      );
    } finally {
      setLoading(false);
    }
  };

  const resetAnalysis = () => {
    setFile(null);
    setResult(null);
    setSelectedHistoryId(null);
    setError("");

    const input = document.getElementById("xray-upload");
    if (input) input.value = "";
  };

  const openHistoryItem = (entry) => {
    setResult(entry);
    setSelectedHistoryId(entry.id);
    setError("");
    setFile(null);

    const input = document.getElementById("xray-upload");
    if (input) input.value = "";

    window.scrollTo({
      top: 0,
      behavior: "smooth",
    });
  };

  const deleteHistoryItem = (event, id) => {
    event.stopPropagation();

    setHistory((previousHistory) =>
      previousHistory.filter((item) => item.id !== id)
    );

    if (selectedHistoryId === id) {
      setResult(null);
      setSelectedHistoryId(null);
    }
  };

  const clearHistory = () => {
    setHistory([]);
    setResult(null);
    setSelectedHistoryId(null);
    setFile(null);
    setError("");

    const input = document.getElementById("xray-upload");
    if (input) input.value = "";
  };

  const prediction = result?.prediction;
  const isPneumonia = prediction?.predicted_class === 1;

  const formatPercent = (value) =>
    `${(Number(value || 0) * 100).toFixed(2)}%`;

  const formatDate = (date) =>
    new Date(date).toLocaleString("en-IN", {
      dateStyle: "medium",
      timeStyle: "short",
    });

  return (
    <div className="app">
      <header className="navbar">
        <div className="brand">
          <div className="brand-icon">
            <HeartPulse size={25} />
          </div>

          <div>
            <h2>MedVision AI</h2>
            <span>Medical Imaging Intelligence</span>
          </div>
        </div>

        <div className="system-status">
          <span className="status-dot"></span>
          AI System Interface
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <div className="eyebrow">
            <Activity size={15} />
            AI-POWERED CHEST X-RAY ANALYSIS
          </div>

          <h1>
            Intelligent Medical
            <span> Imaging Analysis</span>
          </h1>

          <p>
            Upload a chest X-ray to receive an AI-generated classification
            and visual explanation using Grad-CAM.
          </p>
        </section>

        <section className="workspace">
          <div className="section-heading">
            <div>
              <h2>Chest X-ray Analysis</h2>
              <p>Upload an image to begin the analysis process.</p>
            </div>

            <div className="model-tag">
              <Brain size={16} />
              DenseNet121
            </div>
          </div>

          <div className="upload-card">
            <div className="upload-content">
              {!preview ? (
                <label className="drop-zone" htmlFor="xray-upload">
                  <div className="upload-icon">
                    <Upload size={30} />
                  </div>

                  <h3>Upload Chest X-ray</h3>
                  <p>Choose a JPG or PNG image from your device</p>

                  <span className="browse-button">Browse Files</span>
                  <small>Maximum file size: 10 MB</small>
                </label>
              ) : (
                <div className="preview-area">
                  <div className="preview-heading">
                    <div>
                      <FileImage size={18} />
                      <span>Uploaded X-ray</span>
                    </div>

                    <button
                      className="text-button"
                      onClick={resetAnalysis}
                      disabled={loading}
                    >
                      <RefreshCw size={15} />
                      Change image
                    </button>
                  </div>

                  <img
                    src={preview}
                    alt="Uploaded chest X-ray preview"
                    className="xray-preview"
                  />

                  <p className="file-name">{file?.name}</p>
                </div>
              )}

              <input
                id="xray-upload"
                type="file"
                accept="image/png,image/jpeg"
                onChange={handleFileChange}
                hidden
              />
            </div>

            <button
              className="analyze-button"
              onClick={analyzeImage}
              disabled={!file || loading}
            >
              {loading ? (
                <>
                  <LoaderCircle className="spin" size={19} />
                  Analyzing X-ray...
                </>
              ) : (
                <>
                  <ScanSearch size={19} />
                  Analyze X-ray
                </>
              )}
            </button>

            {loading && (
              <p className="loading-message">
                The AI model is processing your image and generating Grad-CAM.
                Please wait.
              </p>
            )}

            {error && (
              <div className="error-message">
                <AlertCircle size={19} />
                {error}
              </div>
            )}
          </div>
        </section>

        {/* Analysis History */}

        <section className="history-section">
          <div className="history-heading">
            <div>
              <div className="eyebrow">
                <History size={15} />
                PREVIOUS ANALYSES
              </div>

              <h2>Analysis History</h2>

              <p>
                Review results from analyses performed during this session.
              </p>
            </div>

            {history.length > 0 && (
              <button className="clear-history-button" onClick={clearHistory}>
                <Trash2 size={15} />
                Clear History
              </button>
            )}
          </div>

          {history.length === 0 ? (
            <div className="empty-history">
              <div className="empty-history-icon">
                <History size={27} />
              </div>

              <h3>No analysis history yet</h3>

              <p>
                Successfully analyzed X-rays will appear here for this
                browser session.
              </p>
            </div>
          ) : (
            <div className="history-list">
              {history.map((item) => (
                <div
                  className={`history-item ${
                    selectedHistoryId === item.id ? "history-active" : ""
                  }`}
                  key={item.id}
                  onClick={() => openHistoryItem(item)}
                  role="button"
                  tabIndex={0}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" || event.key === " ") {
                      event.preventDefault();
                      openHistoryItem(item);
                    }
                  }}
                >
                  <img
                    src={item.imageDataUrl}
                    alt="Historical X-ray thumbnail"
                    className="history-thumbnail"
                  />

                  <div className="history-details">
                    <h3>{item.filename}</h3>

                    <span
                      className={`history-prediction ${
                        item.prediction.predicted_class === 1
                          ? "pneumonia"
                          : "normal"
                      }`}
                    >
                      {item.prediction.predicted_label}
                    </span>

                    <div className="history-date">
                      <Clock3 size={13} />
                      {formatDate(item.createdAt)}
                    </div>
                  </div>

                  <div className="history-confidence">
                    <strong>
                      {formatPercent(item.prediction.confidence)}
                    </strong>
                    <span>Model score</span>
                  </div>

                  <button
                    className="history-view-button"
                    title="View analysis"
                    onClick={(event) => {
                      event.stopPropagation();
                      openHistoryItem(item);
                    }}
                  >
                    <Eye size={17} />
                  </button>

                  <button
                    className="history-delete-button"
                    title="Delete analysis"
                    onClick={(event) =>
                      deleteHistoryItem(event, item.id)
                    }
                  >
                    <Trash2 size={17} />
                  </button>
                </div>
              ))}
            </div>
          )}
        </section>

        {/* Analysis Results */}

        {result && prediction && (
          <section className="results-section">
            <div className="results-title">
              <div>
                <div className="eyebrow">
                  <CheckCircle2 size={15} />
                  ANALYSIS COMPLETED
                </div>

                <h2>Analysis Results</h2>

                <p>
                  {selectedHistoryId
                    ? "Viewing the selected analysis."
                    : "AI-generated output for the uploaded image."}
                </p>
              </div>

              <button className="text-button" onClick={resetAnalysis}>
                <RefreshCw size={15} />
                New Analysis
              </button>
            </div>

            <div className="result-grid">
              <div className="result-card prediction-card">
                <div className="result-card-heading">
                  <Brain size={19} />
                  <span>Predicted Classification</span>
                </div>

                <div
                  className={`prediction-value ${
                    isPneumonia ? "pneumonia" : "normal"
                  }`}
                >
                  {prediction.predicted_label}
                </div>

                <p className="result-description">
                  Model classification: {prediction.predicted_class}
                </p>
              </div>

              <div className="result-card">
                <div className="result-card-heading">
                  <Activity size={19} />
                  <span>Model Score</span>
                </div>

                <div className="confidence-value">
                  {formatPercent(prediction.confidence)}
                </div>

                <p className="result-description">
                  Confidence score for the predicted class
                </p>
              </div>
            </div>

            <div className="result-card probability-card">
              <h3>Class Probability Scores</h3>

              <div className="probability-row">
                <div className="probability-label">
                  <span>Normal</span>
                  <strong>
                    {formatPercent(prediction.probabilities?.Normal)}
                  </strong>
                </div>

                <div className="progress-track">
                  <div
                    className="progress-fill normal-fill"
                    style={{
                      width: formatPercent(prediction.probabilities?.Normal),
                    }}
                  />
                </div>
              </div>

              <div className="probability-row">
                <div className="probability-label">
                  <span>Pneumonia</span>
                  <strong>
                    {formatPercent(prediction.probabilities?.Pneumonia)}
                  </strong>
                </div>

                <div className="progress-track">
                  <div
                    className="progress-fill pneumonia-fill"
                    style={{
                      width: formatPercent(
                        prediction.probabilities?.Pneumonia
                      ),
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Grad-CAM Visualization */}

            <div className="result-card gradcam-card">
              <div className="gradcam-heading">
                <div>
                  <h3>Visual Model Explanation</h3>

                  <p>
                    Compare the original chest X-ray with the Grad-CAM
                    visualization generated by the AI model.
                  </p>
                </div>

                <ScanSearch size={23} />
              </div>

              <div className="visualization-grid">
                <div className="visualization-panel">
                  <div className="visualization-label">
                    <FileImage size={17} />
                    Original Chest X-ray
                  </div>

                  <div className="visualization-image-container">
                    <img
                      src={result.imageDataUrl}
                      alt="Original chest X-ray"
                      className="comparison-image"
                    />
                  </div>

                  <p className="visualization-caption">
                    Original image uploaded for analysis.
                  </p>
                </div>

                <div className="visualization-panel">
                  <div className="visualization-label">
                    <ScanSearch size={17} />
                    Grad-CAM Output
                  </div>

                  <div className="visualization-image-container">
                    {result.gradcam_image ? (
                      <img
                        src={`data:image/png;base64,${result.gradcam_image}`}
                        alt="Grad-CAM visualization"
                        className="comparison-image"
                      />
                    ) : (
                      <p className="result-description">
                        Grad-CAM visualization is unavailable.
                      </p>
                    )}
                  </div>

                  <p className="visualization-caption">
                    Visual representation of image regions influencing
                    the model output.
                  </p>
                </div>
              </div>

              <div className="heatmap-guide">
                <div className="heatmap-guide-icon">
                  <Brain size={20} />
                </div>

                <div>
                  <strong>Understanding Grad-CAM</strong>

                  <p>
                    Warmer colors such as red and yellow generally indicate
                    regions with greater influence on the model's prediction,
                    while cooler colors indicate comparatively lower
                    influence. These regions are not necessarily infected
                    areas or confirmed abnormalities.
                  </p>
                </div>
              </div>
            </div>

            <div className="disclaimer">
              <ShieldCheck size={20} />

              <div>
                <strong>Research and educational use only</strong>

                <p>
                  This prototype is not a medical device and does not provide
                  a medical diagnosis. Model scores and Grad-CAM visualizations
                  must not be used to make clinical decisions. Consult a
                  qualified healthcare professional for medical assessment.
                </p>
              </div>
            </div>
          </section>
        )}

        <footer>
          <p>MedVision AI · AI-Assisted Medical Imaging Project</p>
          <span>Powered by PyTorch, DenseNet121 & Grad-CAM</span>
        </footer>
      </main>
    </div>
  );
}

export default App;
