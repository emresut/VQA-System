import { useState } from "react";
import "./App.css";

const sampleVideos = ["sample_video_01.mp4", "sample_video_02.mp4"];

function App() {
  const [video, setVideo] = useState(null);
  const [selectedSample, setSelectedSample] = useState("");
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [showPreview, setShowPreview] = useState(false);

  const handleSampleSelect = (sampleVideo) => {
    if (video) {
      setError("Örnek video seçmek için önce yüklenen dosyayı kaldırın.");
      return;
    }

    setSelectedSample(sampleVideo);
    setVideo(null);
    setAnswer("");
    setError("");
    setShowPreview(false);
  };

  const handleVideoSelect = (e) => {
    const selectedFile = e.target.files[0];

    if (!selectedFile) return;

    setVideo(selectedFile);
    setSelectedSample("");
    setAnswer("");
    setError("");
    setShowPreview(false);
  };

  const removeSelectedVideo = () => {
    setVideo(null);
    setAnswer("");
    setError("");
    setShowPreview(false);

    const fileInput = document.getElementById("video-upload");
    if (fileInput) {
      fileInput.value = "";
    }
  };

  const removeSelectedSample = () => {
    setSelectedSample("");
    setAnswer("");
    setError("");
    setShowPreview(false);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();

    setAnswer("");
    setError("");

    if (!video && !selectedSample) {
      setError("Lütfen bir video dosyası seçin veya örnek video kullanın.");
      return;
    }

    if (!question.trim()) {
      setError("Lütfen bir soru girin.");
      return;
    }

    const formData = new FormData();

    if (video) {
      formData.append("video", video);
    }

    if (selectedSample) {
      formData.append("sample_video", selectedSample);
    }

    formData.append("question", question);

    try {
      setLoading(true);

      const response = await fetch("http://127.0.0.1:5000/api/analyze-video", {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!data.success) {
        setError(data.error || "Analiz sırasında bir hata oluştu.");
        return;
      }

      setAnswer(data.answer);
    } catch (err) {
      setError("Backend sunucusuna bağlanılamadı.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="page">
      <div className="sample-panel">
        <div className="sample-title">Örnek Videolar</div>

        {sampleVideos.map((sampleVideo) => (
          <div
            key={sampleVideo}
            className={
              selectedSample === sampleVideo
                ? "sample-item selected"
                : "sample-item"
            }
            onClick={() => handleSampleSelect(sampleVideo)}
          >
            {sampleVideo}
          </div>
        ))}
      </div>

      <div className="card">
        <h1>Video Question Answering System</h1>

        <p className="subtitle">
          Yüklediğiniz videodaki doğal unsurlar hakkında yüzdelik, varlık,
          zaman aralığı, sıralama, baskınlık ve sıra karşılaştırması bakımından
          sorular sorabilirsiniz. Sınıflar ormanlık alan, su, topraklık alan ve
          taşlık alan bazındadır.
        </p>

        <form onSubmit={handleSubmit}>
          <label>Video Dosyası</label>

          <input
            id="video-upload"
            type="file"
            accept="video/*"
            onChange={handleVideoSelect}
          />

          {selectedSample && (
            <div className="selected-file-row">
              <span>Seçilen örnek video: {selectedSample}</span>
              <button
                type="button"
                className="remove-file-button"
                onClick={removeSelectedSample}
              >
                ×
              </button>
            </div>
          )}

          {video && (
            <div className="selected-file-row">
              <span>Seçilen dosya: {video.name}</span>
              <button
                type="button"
                className="remove-file-button"
                onClick={removeSelectedVideo}
              >
                ×
              </button>
            </div>
          )}

          {(video || selectedSample) && (
            <button
              type="button"
              className="preview-button"
              onClick={() => setShowPreview(!showPreview)}
            >
              {showPreview ? "Önizlemeyi Kapat" : "Videoyu İzle"}
            </button>
          )}

          {showPreview && selectedSample && (
            <video className="video-preview" controls>
              <source
                src={`/sample_videos/${selectedSample}`}
                type="video/mp4"
              />
              Tarayıcınız video oynatmayı desteklemiyor.
            </video>
          )}

          {showPreview && video && (
            <video className="video-preview" controls>
              <source src={URL.createObjectURL(video)} type={video.type} />
              Tarayıcınız video oynatmayı desteklemiyor.
            </video>
          )}

          <label>Soru</label>

          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
          />

          <button type="submit" disabled={loading}>
            {loading ? "Analiz ediliyor..." : "Analiz Et"}
          </button>
        </form>

        {error && <div className="error">{error}</div>}

        {answer && (
          <div className="answer-box">
            <h2>Cevap</h2>
            <p>{answer}</p>
          </div>
        )}
      </div>
    </div>
  );
}

export default App;