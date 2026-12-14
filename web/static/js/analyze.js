(() => {
  const checkoutBtn = document.getElementById("analyze-checkout");
  const statusEl = document.getElementById("analyze-status");
  if (checkoutBtn) {
    checkoutBtn.addEventListener("click", async () => {
      if (statusEl) statusEl.textContent = "Starting checkout…";
      try {
        const response = await fetch("/api/analyze/checkout", { method: "POST" });
        const data = await response.json();
        if (!response.ok) throw new Error(data.error || "Checkout failed");
        window.location.href = data.url;
      } catch (error) {
        if (statusEl) statusEl.textContent = String(error.message || error);
      }
    });
  }

  const form = document.getElementById("upload-form");
  const uploadStatus = document.getElementById("upload-status");
  if (!form) return;

  const readAsBase64 = (file) =>
    new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => {
        const result = String(reader.result || "");
        const base64 = result.includes(",") ? result.split(",")[1] : result;
        resolve(base64);
      };
      reader.onerror = () => reject(reader.error || new Error("read failed"));
      reader.readAsDataURL(file);
    });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const matrix = form.matrix.files[0];
    const metadata = form.metadata.files[0];
    if (!matrix || !metadata) return;
    if (uploadStatus) uploadStatus.textContent = "Uploading…";
    try {
      const payload = {
        job_id: form.job_id.value,
        token: form.token.value,
        matrix_name: matrix.name,
        metadata_name: metadata.name,
        matrix_b64: await readAsBase64(matrix),
        metadata_b64: await readAsBase64(metadata),
      };
      const response = await fetch("/api/analyze/upload", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await response.json();
      if (!response.ok) throw new Error(data.error || "Upload failed");
      if (uploadStatus) uploadStatus.textContent = "Analysis started. Opening results…";
      window.location.href = data.results_url;
    } catch (error) {
      if (uploadStatus) uploadStatus.textContent = String(error.message || error);
    }
  });
})();
