document.addEventListener("DOMContentLoaded", async () => {
    // Initialize Icons
    lucide.createIcons();

    // Setup Particles (Slow/Idle mode)
    let particlesContainer;
    try {
        particlesContainer = await tsParticles.loadPreset("tsparticles", "stars", {
            background: { color: "transparent" },
            particles: {
                color: { value: "#ffffff" },
                move: { speed: 0.5 },
                opacity: { value: { min: 0.1, max: 0.5 } },
                size: { value: { min: 1, max: 2 } }
            }
        });
    } catch (e) { console.warn("Particles failed to load", e); }

    const THEME_COLORS = {
        "Default":    { color: "#38bdf8", glow: "rgba(56, 189, 248, 0.6)" },
        "Normal":     { color: "#10b981", glow: "rgba(16, 185, 129, 0.6)" },
        "Mild":       { color: "#eab308", glow: "rgba(234, 179, 8, 0.6)" },
        "Moderate":   { color: "#f97316", glow: "rgba(249, 115, 22, 0.6)" },
        "Severe":     { color: "#ef4444", glow: "rgba(239, 68, 68, 0.6)" }
    };

    function updateSystemColor(stageType) {
        const theme = THEME_COLORS[stageType] || THEME_COLORS["Default"];
        document.documentElement.style.setProperty('--sys-color', theme.color);
        document.documentElement.style.setProperty('--sys-glow', theme.glow);
        
        // Update particles color slightly to match theme
        if (particlesContainer) {
            particlesContainer.options.particles.color.value = theme.color;
            particlesContainer.refresh();
        }
    }

    // --- DOM Elements ---
    const dropZone = document.getElementById("drop-zone");
    const fileInput = document.getElementById("file-input");
    const previewContainer = document.getElementById("preview-container");
    const imagePreview = document.getElementById("image-preview");
    const btnChange = document.getElementById("btn-change");
    const btnAnalyze = document.getElementById("btn-analyze");
    
    let currentActiveFile = null;

    // Stages
    const stageUpload = document.getElementById("upload-stage");
    const stageScanning = document.getElementById("scanning-stage");
    const stageResult = document.getElementById("result-stage");
    
    function setStage(stageEl) {
        [stageUpload, stageScanning, stageResult].forEach(el => {
            el.classList.remove("stage-active");
            el.classList.add("stage-hidden");
        });
        stageEl.classList.remove("stage-hidden");
        stageEl.classList.add("stage-active");
    }

    // Telemetry Elements
    const scanPreview = document.getElementById("scan-preview");
    const scanProgress = document.getElementById("scan-progress");
    const telemetryLogs = document.getElementById("telemetry-logs");

    // Result Elements
    const resultImage = document.getElementById("result-image");
    const predictionText = document.getElementById("prediction-text");
    const metaTime = document.getElementById("meta-time");
    
    const btnReset = document.getElementById("btn-reset");

    // --- Interaction Binding ---
    dropZone.addEventListener("click", () => fileInput.click());
    dropZone.addEventListener("dragover", e => { e.preventDefault(); dropZone.classList.add("dragover"); });
    dropZone.addEventListener("dragleave", () => dropZone.classList.remove("dragover"));
    dropZone.addEventListener("drop", e => {
        e.preventDefault();
        dropZone.classList.remove("dragover");
        if (e.dataTransfer.files.length) handleFile(e.dataTransfer.files[0]);
    });
    fileInput.addEventListener("change", e => {
        if (e.target.files.length) handleFile(e.target.files[0]);
    });

    function handleFile(file) {
        if (!file.type.match('image.*')) {
            alert("System Error: Invalid File Format. Only JPG/PNG permitted.");
            return;
        }

        currentActiveFile = file;

        // Generate Preview
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            scanPreview.src = e.target.result;
            resultImage.src = e.target.result;
            
            // Show preview UI instead of starting immediately
            dropZone.classList.add("hidden");
            previewContainer.classList.remove("hidden");
        };
        reader.readAsDataURL(file);
    }

    btnChange.addEventListener("click", () => {
        currentActiveFile = null;
        fileInput.value = "";
        previewContainer.classList.add("hidden");
        dropZone.classList.remove("hidden");
    });

    btnAnalyze.addEventListener("click", () => {
        if(!currentActiveFile) return;
        previewContainer.classList.add("hidden");
        dropZone.classList.remove("hidden"); // Reset state for future
        startAnalysisSequence(currentActiveFile);
    });

    async function startAnalysisSequence(file) {
        // Switch to Scanning UI
        setStage(stageScanning);
        updateSystemColor("Default");
        
        // Speed up particles!
        if (particlesContainer) {
            particlesContainer.options.particles.move.speed = 3;
            particlesContainer.refresh();
        }

        // Start Fake visual scan progress
        let fakeProgress = 0;
        const scanInterval = setInterval(() => {
            fakeProgress += (Math.random() * 5);
            if(fakeProgress > 90) fakeProgress = 90; // Wait for API
            scanProgress.style.width = `${fakeProgress}%`;
            
            // Random logs
            const logs = [
                "Extracting 2D convolutional features...",
                "Running ResNet activation layers...",
                "Mapping hippocampal atrophy...",
                "Pooling neural weights...",
                "Awaiting final tensor output..."
            ];
            telemetryLogs.innerHTML = `<li>> ${logs[Math.floor(Math.random() * logs.length)]}</li>`;
        }, 800);

        // Actual API Call
        const formData = new FormData();
        formData.append("file", file);

        try {
            const apiPromise = fetch("/api/predict", { method: "POST", body: formData });
            
            // Minimum scan time 3.5 seconds for UX dramatically
            const timePromise = new Promise(resolve => setTimeout(resolve, 3500));
            
            const [response] = await Promise.all([apiPromise, timePromise]);
            
            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.detail || `Server exception ${response.status}`);
            }

            const data = await response.json();
            
            // Finish scan progress
            clearInterval(scanInterval);
            scanProgress.style.width = `100%`;
            telemetryLogs.innerHTML = `<li>> SEQUENCE COMPLETE.</li>`;
            
            setTimeout(() => {
                showResults(data);
            }, 500);

        } catch (error) {
            clearInterval(scanInterval);
            console.error(error);
            alert("Analysis failed: " + error.message);
            resetSystem();
        }
    }

    function showResults(data) {
        // Classify Color Theme
        let themeKey = "Default";
        const raw = data.raw_class;
        if (raw === "NonDemented") themeKey = "Normal";
        else if (raw === "VeryMildDemented") themeKey = "Mild";
        else if (raw === "MildDemented") themeKey = "Moderate";
        else if (raw === "ModerateDemented") themeKey = "Severe";

        updateSystemColor(themeKey);

        // Set Text Data
        predictionText.textContent = data.predicted_stage;
        
        // Format Timestamp
        const now = new Date();
        metaTime.textContent = now.toLocaleTimeString() + "." + now.getMilliseconds();
        
        // Show Stage
        setStage(stageResult);

        // Slow down particles
        if (particlesContainer) {
            particlesContainer.options.particles.move.speed = 0.5;
            particlesContainer.refresh();
        }
    }

    function animateValue(textObj, barObj, start, end, duration) {
        let startTimestamp = null;
        const step = (timestamp) => {
            if (!startTimestamp) startTimestamp = timestamp;
            const progress = Math.min((timestamp - startTimestamp) / duration, 1);
            
            // Ease out cubic
            const easeProgress = 1 - Math.pow(1 - progress, 3);
            const currentVal = start + easeProgress * (end - start);
            
            textObj.textContent = currentVal.toFixed(2) + "%";
            barObj.style.width = currentVal + "%";
            
            if (progress < 1) {
                window.requestAnimationFrame(step);
            } else {
                textObj.textContent = end.toFixed(2) + "%";
                barObj.style.width = end + "%";
            }
        };
        window.requestAnimationFrame(step);
    }

    function resetSystem() {
        setStage(stageUpload);
        updateSystemColor("Default");
        fileInput.value = "";
    }

    btnReset.addEventListener("click", resetSystem);
});
