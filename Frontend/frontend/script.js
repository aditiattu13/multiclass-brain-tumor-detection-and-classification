
document.addEventListener("DOMContentLoaded", () => {
  const imageInput = document.getElementById("imageInput");
  const dropzone = document.getElementById("dropzone");
  const uploadForm = document.getElementById("uploadForm");
  const analyzeButton = document.getElementById("analyzeButton");
  const fileDetails = document.getElementById("fileDetails");
  const fileName = document.getElementById("fileName");
  const fileSize = document.getElementById("fileSize");
  const removeFile = document.getElementById("removeFile");
  const previewEmpty = document.getElementById("previewEmpty");
  const imagePreview = document.getElementById("imagePreview");
  const previewFilename = document.getElementById("previewFilename");
  const toast = document.getElementById("toast");

  let selectedFile = null;
  let previewUrl = null;
  let toastTimer = null;

  function showToast(message) {
    if (!toast) {
      alert(message);
      return;
    }

    toast.textContent = message;
    toast.classList.remove("hidden");

    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => {
      toast.classList.add("hidden");
    }, 5000);
  }

  function prettyClass(value) {
    return String(value || "")
      .replaceAll("_", " ")
      .replace(/\b\w/g, letter => letter.toUpperCase());
  }

  function formatBytes(bytes) {
    if (bytes < 1024 * 1024) {
      return `${(bytes / 1024).toFixed(0)} KB`;
    }

    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setSelectedFile(file) {
    if (!file) return;

    const validTypes = ["image/jpeg", "image/png"];
    const validExtensions = /\.(jpe?g|png)$/i.test(file.name);

    if (!validTypes.includes(file.type) && !validExtensions) {
      showToast("Please choose a JPG, JPEG, or PNG image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      showToast("This image is larger than 10 MB. Choose a smaller file.");
      return;
    }

    if (file.size === 0) {
      showToast("The selected file is empty. Please choose another image.");
      return;
    }

    selectedFile = file;

    if (imageInput) {
      const dataTransfer = new DataTransfer();
      dataTransfer.items.add(file);
      imageInput.files = dataTransfer.files;
    }

    if (fileName) fileName.textContent = file.name;
    if (fileSize) fileSize.textContent = formatBytes(file.size);

    if (fileDetails) fileDetails.classList.remove("hidden");
    if (analyzeButton) analyzeButton.disabled = false;

    if (previewEmpty) previewEmpty.classList.add("hidden");
    if (imagePreview) imagePreview.classList.remove("hidden");

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }

    previewUrl = URL.createObjectURL(file);

    if (imagePreview) imagePreview.src = previewUrl;

    if (previewFilename) {
      previewFilename.textContent = file.name;
      previewFilename.classList.remove("hidden");
    }

    const resultsSection = document.getElementById("resultsSection");
    if (resultsSection) resultsSection.classList.add("hidden");
  }

  function clearSelectedFile() {
    selectedFile = null;

    if (imageInput) imageInput.value = "";
    if (fileDetails) fileDetails.classList.add("hidden");
    if (analyzeButton) analyzeButton.disabled = true;

    if (imagePreview) {
      imagePreview.classList.add("hidden");
      imagePreview.removeAttribute("src");
    }

    if (previewFilename) previewFilename.classList.add("hidden");
    if (previewEmpty) previewEmpty.classList.remove("hidden");

    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      previewUrl = null;
    }

    const resultsSection = document.getElementById("resultsSection");
    if (resultsSection) resultsSection.classList.add("hidden");
  }

  // Select an image
  if (imageInput) {
    imageInput.addEventListener("change", () => {
      if (imageInput.files && imageInput.files[0]) {
        setSelectedFile(imageInput.files[0]);
      }
    });
  }

  if (removeFile) {
    removeFile.addEventListener("click", clearSelectedFile);
  }

  // Drag and drop
  if (dropzone) {
    ["dragenter", "dragover"].forEach(eventName => {
      dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.add("dragging");
      });
    });

    ["dragleave", "drop"].forEach(eventName => {
      dropzone.addEventListener(eventName, event => {
        event.preventDefault();
        dropzone.classList.remove("dragging");
      });
    });

    dropzone.addEventListener("drop", event => {
      const file = event.dataTransfer?.files?.[0];
      if (file) setSelectedFile(file);
    });
  }

  // Check API and saved model
  async function checkApiHealth() {
    const dot = document.getElementById("apiDot");
    const status = document.getElementById("apiStatus");
    const modelStatus = document.getElementById("modelStatus");
    const modelSubstatus = document.getElementById("modelSubstatus");

    try {
      const response = await fetch("/api/health");
      if (!response.ok) throw new Error("Health check failed");

      const data = await response.json();

      if (dot) {
        dot.classList.remove("offline");
        dot.classList.add("online");
      }

      if (status) status.textContent = "REST API connected";

      if (modelStatus) {
        modelStatus.textContent = data.model_file_found
          ? "Model available"
          : "Model missing";
      }

      if (modelSubstatus) {
        modelSubstatus.textContent = data.model_file_found
          ? "Prediction service ready"
          : "Check the saved model path";
      }

      if (!data.model_file_found) {
        showToast("The API is running, but the saved model was not found. Check api_server.py.");
      }
    } catch (error) {
      if (dot) {
        dot.classList.remove("online");
        dot.classList.add("offline");
      }

      if (status) status.textContent = "API not connected";
      if (modelStatus) modelStatus.textContent = "Offline";
      if (modelSubstatus) modelSubstatus.textContent = "Start api_server.py";
    }
  }

  // Display class probabilities
  function displayProbabilities(probabilities) {
    const probabilityList = document.getElementById("probabilityList");
    if (!probabilityList) return;

    probabilityList.replaceChildren();

    if (!Array.isArray(probabilities) || probabilities.length === 0) {
      const message = document.createElement("p");
      message.textContent = "No class scores were returned by the API.";
      probabilityList.appendChild(message);
      return;
    }

    probabilities.forEach(item => {
      const rawProbability = Number(item.probability);
      if (!Number.isFinite(rawProbability)) return;

      const value = Math.max(0, Math.min(100, rawProbability));

      const row = document.createElement("div");
      row.className = "probability-row";

      const top = document.createElement("div");
      top.className = "probability-top";

      const label = document.createElement("span");
      label.textContent = prettyClass(item.class);

      const score = document.createElement("span");
      score.textContent = `${value.toFixed(2)}%`;

      top.append(label, score);

      const track = document.createElement("div");
      track.className = "probability-track";

      const bar = document.createElement("span");
      bar.style.width = `${value}%`;

      track.appendChild(bar);
      row.append(top, track);
      probabilityList.appendChild(row);
    });
  }

  // Analyze uploaded MRI image
  if (uploadForm) {
    uploadForm.addEventListener("submit", async event => {
      event.preventDefault();

      if (!selectedFile) {
        showToast("Please choose an MRI image first.");
        return;
      }

      if (!analyzeButton) {
        showToast("Analyze button was not found in the page.");
        return;
      }

      const originalButtonContent = analyzeButton.innerHTML;

      analyzeButton.disabled = true;
      analyzeButton.innerHTML = "<span>Analyzing image…</span>";

      try {
        const formData = new FormData();
        formData.append("image", selectedFile);

        const response = await fetch("/api/predict", {
          method: "POST",
          body: formData
        });

        let data;

        try {
          data = await response.json();
        } catch {
          throw new Error("Invalid API response. Check the Flask terminal.");
        }

        if (!response.ok) {
          throw new Error(data.error || `Prediction failed (${response.status}).`);
        }

        if (!data.prediction) {
          throw new Error("The API response did not contain a prediction.");
        }

        const confidence = Number(data.confidence);

        if (!Number.isFinite(confidence)) {
          throw new Error("The API returned an invalid confidence score.");
        }

        const predictionName = document.getElementById("predictionName");
        const confidenceValue = document.getElementById("confidenceValue");
        const confidenceBar = document.getElementById("confidenceBar");
        const resultFilename = document.getElementById("resultFilename");
        const resultsSection = document.getElementById("resultsSection");

        if (predictionName) {
          predictionName.textContent = prettyClass(data.prediction);
        }

        if (confidenceValue) {
          confidenceValue.textContent = `${confidence.toFixed(2)}%`;
        }

        if (confidenceBar) {
          confidenceBar.style.width =
            `${Math.max(0, Math.min(100, confidence))}%`;
        }

        if (resultFilename) {
          resultFilename.textContent =
            `File: ${data.filename || selectedFile.name}`;
        }

        displayProbabilities(data.probabilities);

        if (resultsSection) {
          resultsSection.classList.remove("hidden");
          resultsSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
          });
        }
      } catch (error) {
        console.error("MRI analysis failed:", error);
        showToast(error.message || "Could not connect to the prediction API.");
      } finally {
        analyzeButton.disabled = !selectedFile;
        analyzeButton.innerHTML = originalButtonContent;
      }
    });
  } else {
    console.error("Upload form with id='uploadForm' was not found.");
  }

  checkApiHealth();
});
