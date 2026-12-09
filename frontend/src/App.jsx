import { useRef, useState } from "react";
import "./App.css";

const MODEL_OPTIONS = [
  { value: "CNN", label: "CNN" },
  { value: "RF", label: "Random Forest (RF)" },
  { value: "SVM", label: "SVM" },
  { value: "ENSEMBLE", label: "Kết hợp cả 3 mô hình (bỏ phiếu)" },
];

const LABEL_NAMES = {
  cat: "Mèo",
  dog: "Chó",
};

const MODEL_LABELS = {
  CNN: "CNN",
  RF: "Random Forest",
  SVM: "SVM",
  ENSEMBLE: "Kết hợp CNN + SVM + RF",
};

const CARE_GUIDES = {
  cat: [
    {
      icon: "🍗",
      title: "Dinh dưỡng",
      description:
        "Cung cấp thức ăn phù hợp với độ tuổi, đầy đủ dinh dưỡng. Không cho mèo ăn thực phẩm độc hại như hành, tỏi và chocolate.",
    },
    {
      icon: "💧",
      title: "Nước uống",
      description:
        "Luôn chuẩn bị nước sạch, thay nước thường xuyên và khuyến khích mèo uống đủ nước.",
    },
    {
      icon: "🧼",
      title: "Vệ sinh",
      description:
        "Vệ sinh khay cát thường xuyên, giữ nơi ở sạch sẽ và chải lông phù hợp với bộ lông.",
    },
    {
      icon: "🏃",
      title: "Vận động",
      description:
        "Dành thời gian chơi cùng mèo, sử dụng đồ chơi để kích thích vận động và hạn chế tình trạng ít hoạt động.",
    },
    {
      icon: "🏥",
      title: "Theo dõi sức khỏe",
      description:
        "Theo dõi việc ăn uống, đi vệ sinh và hành vi. Đưa mèo đến bác sĩ thú y khi có biểu hiện bất thường.",
    },
  ],

  dog: [
    {
      icon: "🍖",
      title: "Dinh dưỡng",
      description:
        "Cung cấp thức ăn phù hợp với độ tuổi, kích thước và mức độ hoạt động. Tránh chocolate, nho và hành, tỏi.",
    },
    {
      icon: "💧",
      title: "Nước uống",
      description:
        "Đảm bảo chó luôn có nước sạch để uống, đặc biệt sau khi vận động.",
    },
    {
      icon: "🛁",
      title: "Vệ sinh",
      description:
        "Tắm và chải lông phù hợp, vệ sinh tai, răng và móng định kỳ.",
    },
    {
      icon: "🏃",
      title: "Vận động",
      description:
        "Cho chó đi dạo và vui chơi thường xuyên, điều chỉnh cường độ theo độ tuổi và thể trạng.",
    },
    {
      icon: "🏥",
      title: "Theo dõi sức khỏe",
      description:
        "Theo dõi cân nặng, khả năng ăn uống và hành vi. Thực hiện tiêm phòng, phòng ký sinh trùng và khám thú y định kỳ.",
    },
  ],
};

export default function App() {
  const [image, setImage] = useState(null);
  const [result, setResult] = useState(null);
  const [selectedModel, setSelectedModel] = useState("CNN");
  const [cameraOpen, setCameraOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const videoRef = useRef(null);
  const streamRef = useRef(null);
  const fileRef = useRef(null);

  function chooseImage(event) {
    const file = event.target.files?.[0];
    if (!file) return;

    if (!file.type.startsWith("image/")) {
      setError("Vui lòng chọn một file hình ảnh.");
      return;
    }

    setError("");
    setResult(null);
    setImage(URL.createObjectURL(file));
  }

  async function openCamera() {
    try {
      setError("");
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "environment" },
        audio: false,
      });

      streamRef.current = stream;
      setCameraOpen(true);

      requestAnimationFrame(() => {
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play().catch(() => { });
        }
      });
    } catch {
      setError("Không mở được camera. Hãy kiểm tra quyền truy cập camera.");
    }
  }

  function closeCamera() {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    setCameraOpen(false);
  }

  function takePhoto() {
    const video = videoRef.current;
    if (!video || !video.videoWidth) {
      setError("Camera chưa sẵn sàng. Vui lòng thử lại.");
      return;
    }

    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);

    setImage(canvas.toDataURL("image/jpeg", 0.9));
    setResult(null);
    setError("");
    closeCamera();
  }

  // bắt đầu nhận diện ảnh
  async function recognizeImage() {
    if (!image) {
      setError("Vui lòng chụp ảnh hoặc tải ảnh lên trước.");
      return;
    }

    try {
      setLoading(true);
      setError("");
      setResult(null);

      const response = await fetch(image);
      const blob = await response.blob();

      const formData = new FormData();
      formData.append("image", blob, "pet-image.jpg");
      formData.append("model", selectedModel);

      const apiResponse = await fetch("http://127.0.0.1:5000/api/predict", {
        method: "POST",
        body: formData,
      });

      const data = await apiResponse.json();

      if (!apiResponse.ok || !data.success) {
        throw new Error(data.message || "Nhận diện thất bại.");
      }

      const prediction = data.prediction;
      const label = LABEL_NAMES[prediction] || prediction;
      const voteInfo = data.votes
        ? `CNN, SVM và RF đã bỏ phiếu. Mèo: ${data.votes.cat ?? 0} phiếu; Chó: ${data.votes.dog ?? 0} phiếu.`
        : `${data.model} đã xử lý ảnh thành công.`;

      setResult({
        label,
        rawLabel: prediction,
        confidence: data.confidence,
        probabilities: data.probabilities,
        model: data.model,
        selectedModel: data.selected_model,
        modelResults: data.model_results,
        votes: data.votes,
        tieBreak: data.tie_break,
        description:
          selectedModel === "ENSEMBLE"
            ? voteInfo
            : `${data.model} đã xử lý ảnh thành công.`,
        careGuide: CARE_GUIDES[prediction] || [],
      });
    } catch (err) {
      setError(err.message || "Không thể kết nối Flask Backend.");
    } finally {
      setLoading(false);
    }
  }

  function getModelPrediction(modelKey) {
    const modelResult = result?.modelResults?.[modelKey];
    if (!modelResult) return null;
    const modelLabel = LABEL_NAMES[modelResult.prediction] || modelResult.prediction;
    return modelLabel;
  }

  return (
    <main className="app">
      <header className="topbar">
        <a className="brand" href="#home">
          <span className="brand-icon">🐾</span>
          <span>PetVision</span>
        </a>
        <span className="topbar-note">AI PET RECOGNITION</span>
      </header>

      <section className="hero" id="home">
        <span className="eyebrow">NHẬN DIỆN THÚ CƯNG</span>
        <h1>Người bạn nhỏ của bạn là ai?</h1>
        <p>Chụp ảnh hoặc tải ảnh thú cưng lên để bắt đầu quá trình nhận diện.</p>
      </section>

      <section className="workspace">
        <div className="upload-card">
          <div className="section-heading">
            <span className="step-number">01</span>
            <div>
              <h2>Chọn hình ảnh</h2>
              <p>Chụp trực tiếp hoặc chọn ảnh có sẵn.</p>
            </div>
          </div>

          <label className="model-select-label" htmlFor="model-select">
            Chọn mô hình nhận diện
          </label>
          <select
            id="model-select"
            className="model-select"
            value={selectedModel}
            onChange={(event) => {
              setSelectedModel(event.target.value);
              setResult(null);
            }}
          >
            {MODEL_OPTIONS.map((option) => (
              <option key={option.value} value={option.value}>
                {option.label}
              </option>
            ))}
          </select>

          {selectedModel === "ENSEMBLE" && (
            <p className="model-hint">
              Mỗi mô hình đóng góp 1 phiếu. Kết quả là loài có nhiều phiếu nhất;
              nếu hòa phiếu, hệ thống ưu tiên kết quả CNN.
            </p>
          )}

          <div className="preview">
            {cameraOpen ? (
              <video ref={videoRef} autoPlay playsInline muted />
            ) : image ? (
              <img src={image} alt="Ảnh thú cưng đã chọn" />
            ) : (
              <div className="empty-state">
                <span className="empty-icon">🐶</span>
                <strong>Ảnh thú cưng của bạn</strong>
                <span>PNG, JPG hoặc JPEG</span>
              </div>
            )}
          </div>

          {error && <p className="error-message">{error}</p>}

          <div className="actions">
            {!cameraOpen ? (
              <button className="button secondary" onClick={openCamera}>
                <span>📷</span> Chụp ảnh
              </button>
            ) : (
              <>
                <button className="button primary" onClick={takePhoto}>
                  Chụp ảnh ngay
                </button>
                <button className="button secondary" onClick={closeCamera}>
                  Đóng camera
                </button>
              </>
            )}

            {!cameraOpen && (
              <button
                className="button secondary"
                onClick={() => fileRef.current?.click()}
              >
                <span>📁</span> Tải ảnh lên
              </button>
            )}

            <input
              ref={fileRef}
              type="file"
              accept="image/*"
              hidden
              onChange={chooseImage}
            />
          </div>

          {!cameraOpen && (
            <button
              className="button primary recognize-button"
              disabled={!image || loading}
              onClick={recognizeImage}
            >
              {loading ? "Đang nhận diện..." : "Nhận diện thú cưng"}
              <span>{loading ? "⏳" : "→"}</span>
            </button>
          )}
        </div>

        <div className="result-card">
          <div className="section-heading">
            <span className="step-number">02</span>
            <div>
              <h2>Kết quả nhận diện</h2>
              <p>Kết quả sẽ hiển thị tại đây.</p>
            </div>
          </div>

          {result ? (
            <div className="result-content">
              <span className="result-emoji">
                {result.label === "Mèo" ? "🐱" : "🐶"}
              </span>

              <span className="status-pill">NHẬN DIỆN HOÀN TẤT</span>

              <h3>{result.label}</h3>
              <p className="model-result-name">Mô hình: {result.model}</p>
              <p>{result.description}</p>

              {result.confidence !== undefined && (
                <div className="confidence">
                  <strong>
                    {result.votes
                      ? `Tỷ lệ phiếu đồng thuận: ${result.confidence}%`
                      : `Độ tin cậy dự đoán: ${Number(result.confidence).toFixed(2)}%`}
                  </strong>
                  <div className="confidence-track">
                    <div
                      className="confidence-fill"
                      style={{ width: `${Math.max(0, Math.min(100, result.confidence))}%` }}
                    />
                  </div>
                </div>
              )}

              {result.probabilities && (
                <div className="probabilities">
                  <p>Mèo: {Number(result.probabilities.cat ?? 0).toFixed(2)}%</p>
                  <p>Chó: {Number(result.probabilities.dog ?? 0).toFixed(2)}%</p>
                </div>
              )}

              {result.votes && (
                <div className="vote-details">
                  <strong>Chi tiết bỏ phiếu</strong>
                  <div className="vote-row">
                    <span>CNN</span>
                    <b>{getModelPrediction("CNN") || "—"}</b>
                  </div>
                  <div className="vote-row">
                    <span>SVM</span>
                    <b>{getModelPrediction("SVM") || "—"}</b>
                  </div>
                  <div className="vote-row">
                    <span>Random Forest</span>
                    <b>{getModelPrediction("RF") || "—"}</b>
                  </div>
                  <p className="vote-summary">
                    Mèo: {result.votes.cat ?? 0} phiếu · Chó: {result.votes.dog ?? 0} phiếu
                  </p>
                  {result.tieBreak && (
                    <p className="model-hint">
                      Hai lớp hòa phiếu. Hệ thống dùng kết quả CNN để phân định.
                    </p>
                  )}
                </div>
              )}

              <div className="care-section">
                <div className="care-heading">
                  <span>💚</span>
                  <div>
                    <h3>Hướng dẫn chăm sóc</h3>
                    <p>Một số lưu ý dành cho thú cưng của bạn</p>
                  </div>
                </div>

                <div className="care-list">
                  {result.careGuide.map((item, index) => (
                    <div className="care-item" key={index}>
                      <div className="care-icon">{item.icon}</div>

                      <div className="care-info">
                        <strong>{item.title}</strong>
                        <p>{item.description}</p>
                      </div>
                    </div>
                  ))}
                </div>

                <p className="care-note">
                  Lưu ý: Đây là thông tin chăm sóc cơ bản,
                  không thay thế tư vấn của bác sĩ thú y.
                </p>
              </div>
            </div>
          ) : (
            <div className="result-empty">
              <span>✨</span>
              <h3>Chờ khám phá</h3>
              <p>Chọn một ảnh để bắt đầu.</p>
            </div>
          )}
        </div>
      </section>

      <footer>
        <p>PetVision · Hệ thống nhận diện chó và mèo</p>
      </footer>
    </main>
  );
}
