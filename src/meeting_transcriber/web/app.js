const $ = (id) => document.getElementById(id);
const dropZone = $("drop-zone");
const fileInput = $("file-input");
const startButton = $("start-button");
const progressPanel = $("progress-panel");
let selectedFile = null;
let currentJob = null;
let currentResultText = "";
let editorOriginalText = "";
let resultDirty = false;
let audioUrl = null;

function formatBytes(bytes) {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

function showFile(file) {
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  selectedFile = file;
  $("file-name").textContent = file.name;
  $("file-size").textContent = formatBytes(file.size);
  $("file-preview").hidden = false;
  audioUrl = URL.createObjectURL(file);
  const audio = $("audio-player");
  audio.pause();
  audio.src = audioUrl;
  audio.load();
  $("audio-player-shell").hidden = false;
  startButton.disabled = false;
}

function clearFile() {
  const audio = $("audio-player");
  audio.pause();
  audio.removeAttribute("src");
  audio.load();
  $("audio-player-shell").hidden = true;
  $("audio-player-shell").classList.remove("is-playing");
  if (audioUrl) URL.revokeObjectURL(audioUrl);
  audioUrl = null;
  selectedFile = null;
  fileInput.value = "";
  $("file-preview").hidden = true;
  startButton.disabled = true;
}

function setProgress(percent, stage) {
  $("progress-fill").style.width = `${percent}%`;
  $("progress-track").setAttribute("aria-valuenow", percent);
  $("progress-percent").textContent = `${percent}%`;
  $("progress-stage").textContent = stage;
}

function setBusy(busy) {
  startButton.disabled = busy || selectedFile === null;
  $("save-hotwords").disabled = busy;
  $("import-hotwords").disabled = busy;
  dropZone.disabled = busy;
}

function setResultText(text) {
  currentResultText = text;
  $("result-text").textContent = text;
}

function resetMinutes() {
  $("minutes-panel").hidden = true;
  $("minutes-text").textContent = "";
  $("minutes-state").textContent = "";
  $("download-minutes").removeAttribute("href");
}

function speakerLabels(text) {
  const labels = new Set();
  const linePattern = /^(\S+)(\s+\d{1,2}:\d{2}:\d{2})$/gm;
  for (const match of text.matchAll(linePattern)) labels.add(match[1]);
  return [...labels];
}

function refreshSpeakerOptions(text, selected = "") {
  const source = $("speaker-source");
  source.replaceChildren();
  const labels = speakerLabels(text);
  if (labels.length === 0) {
    const option = document.createElement("option");
    option.textContent = "未识别到讲话人标签";
    option.value = "";
    source.append(option);
    return;
  }
  for (const label of labels) {
    const option = document.createElement("option");
    option.textContent = label;
    option.value = label;
    source.append(option);
  }
  source.value = labels.includes(selected) ? selected : labels[0];
}

function syncEditedResult() {
  currentResultText = $("result-editor-text").value;
  $("result-text").textContent = currentResultText;
  resultDirty = currentResultText !== editorOriginalText;
  $("editor-state").textContent = resultDirty ? "有未保存修改" : "";
}

function openResultEditor() {
  editorOriginalText = currentResultText;
  $("result-editor-text").value = currentResultText;
  refreshSpeakerOptions(currentResultText);
  resultDirty = false;
  $("editor-state").textContent = "";
  $("editor-panel").hidden = false;
  $("edit-result").hidden = true;
  $("result-editor-text").focus();
}

function cancelResultEdit() {
  setResultText(editorOriginalText);
  resultDirty = false;
  $("editor-panel").hidden = true;
  $("edit-result").hidden = false;
}

function replaceSpeaker() {
  const source = $("speaker-source").value;
  const target = $("speaker-target").value.trim();
  if (!source || !target) {
    $("editor-state").textContent = "请选择讲话人并填写新名称";
    return;
  }
  const escapedSource = source.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const pattern = new RegExp(`^${escapedSource}(\\s+\\d{1,2}:\\d{2}:\\d{2})$`, "gm");
  const text = $("result-editor-text").value.replace(pattern, (_match, timestamp) => `${target}${timestamp}`);
  $("result-editor-text").value = text;
  refreshSpeakerOptions(text, target);
  syncEditedResult();
}

async function saveResult() {
  if (!currentJob) return false;
  const text = $("result-editor-text").value;
  $("save-result").disabled = true;
  $("editor-state").textContent = "保存中…";
  try {
    const response = await fetch(`/api/jobs/${currentJob}/result`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "保存失败");
    editorOriginalText = text;
    setResultText(text);
    resetMinutes();
    resultDirty = false;
    $("editor-state").textContent = "已保存修改";
    return true;
  } catch (error) {
    $("editor-state").textContent = error instanceof Error ? error.message : "保存失败";
    return false;
  } finally {
    $("save-result").disabled = false;
  }
}

async function generateMinutes() {
  if (resultDirty && !(await saveResult())) return false;
  $("meeting-minutes").disabled = true;
  $("minutes-panel").hidden = false;
  $("minutes-state").textContent = "整理中…";
  try {
    const response = await fetch(`/api/jobs/${currentJob}/minutes`);
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "会议纪要生成失败");
    $("minutes-text").textContent = payload.text || "";
    $("download-minutes").href = `/api/jobs/${currentJob}/minutes/download`;
    $("minutes-state").textContent = "已生成";
    return true;
  } catch (error) {
    $("minutes-state").textContent = error instanceof Error ? error.message : "会议纪要生成失败";
    return false;
  } finally {
    $("meeting-minutes").disabled = false;
  }
}

async function sendMinutesEmail() {
  const email = $("minutes-email").value.trim();
  if (!email) {
    $("minutes-state").textContent = "请先填写邮件地址";
    $("minutes-email").focus();
    return;
  }
  if (!(await generateMinutes())) return;
  $("send-minutes").disabled = true;
  $("minutes-state").textContent = "发送中…";
  try {
    const response = await fetch(`/api/jobs/${currentJob}/minutes/email`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "邮件发送失败");
    $("minutes-state").textContent = "邮件已发送";
  } catch (error) {
    $("minutes-state").textContent = error instanceof Error ? error.message : "邮件发送失败";
  } finally {
    $("send-minutes").disabled = false;
  }
}

async function pollJob() {
  try {
    const response = await fetch(`/api/jobs/${currentJob}`);
    if (response.status === 404) {
      localStorage.removeItem("meetingJobId");
      progressPanel.hidden = true;
      setBusy(false);
      return;
    }
    if (!response.ok) throw new Error(`状态查询失败（HTTP ${response.status}）`);
    const job = await response.json();
    setProgress(job.progress, job.stage);
    if (job.status === "done") {
      setResultText(job.result || "");
      $("result-summary").textContent = job.stage;
      $("download-button").href = `/api/jobs/${currentJob}/download`;
      $("result-card").hidden = false;
      $("editor-panel").hidden = true;
      $("edit-result").hidden = false;
      resetMinutes();
      setBusy(false);
      return;
    }
    if (job.status === "error") {
      $("status-message").textContent = job.error || "转录失败，请查看终端错误信息。";
      setBusy(false);
      return;
    }
    window.setTimeout(pollJob, 1000);
  } catch (error) {
    const message = error instanceof Error ? error.message : "网络异常，无法查询转录状态。";
    $("status-message").textContent = `${message}，请重新开始转录。`;
    setBusy(false);
  }
}

async function startTranscription() {
  if (!selectedFile) return;
  setBusy(true);
  progressPanel.hidden = false;
  $("result-card").hidden = true;
  $("status-message").textContent = "";
  setProgress(2, "上传中");
  const form = new FormData();
  form.append("file", selectedFile);
  form.append("hotwords", $("hotwords").value);
  try {
    const response = await fetch("/api/jobs", { method: "POST", body: form });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "上传失败");
    currentJob = payload.job_id;
    localStorage.setItem("meetingJobId", currentJob);
    await pollJob();
  } catch (error) {
    $("status-message").textContent = error.message;
    setBusy(false);
  }
}

async function resumeSavedJob() {
  const saved = localStorage.getItem("meetingJobId");
  if (!saved) return;
  currentJob = saved;
  progressPanel.hidden = false;
  $("result-card").hidden = true;
  setProgress(2, "恢复最近任务");
  await pollJob();
}

async function loadHotwords() {
  const response = await fetch("/api/hotwords");
  if (response.ok) $("hotwords").value = (await response.json()).text || "";
}

async function importHotwords(event) {
  const file = event.target.files[0];
  if (!file) return;
  try {
    $("hotwords").value = await file.text();
    $("save-state").textContent = `已导入 ${file.name}，请保存热词`;
  } catch {
    $("save-state").textContent = "读取 TXT 文件失败";
  } finally {
    event.target.value = "";
  }
}

async function saveHotwords() {
  const response = await fetch("/api/hotwords", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text: $("hotwords").value }) });
  $("save-state").textContent = response.ok ? "已保存，对新任务生效" : "保存失败";
  window.setTimeout(() => { $("save-state").textContent = ""; }, 3000);
}

dropZone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => { if (fileInput.files[0]) showFile(fileInput.files[0]); });
dropZone.addEventListener("dragover", (event) => { event.preventDefault(); dropZone.classList.add("drag-over"); });
dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
dropZone.addEventListener("drop", (event) => { event.preventDefault(); dropZone.classList.remove("drag-over"); if (event.dataTransfer.files[0]) showFile(event.dataTransfer.files[0]); });
$("clear-file").addEventListener("click", clearFile);
$("audio-player").addEventListener("play", () => $("audio-player-shell").classList.add("is-playing"));
$("audio-player").addEventListener("pause", () => $("audio-player-shell").classList.remove("is-playing"));
$("audio-player").addEventListener("ended", () => $("audio-player-shell").classList.remove("is-playing"));
$("start-button").addEventListener("click", startTranscription);
$("save-hotwords").addEventListener("click", saveHotwords);
$("import-hotwords").addEventListener("click", () => $("hotwords-file").click());
$("hotwords-file").addEventListener("change", importHotwords);
$("edit-result").addEventListener("click", openResultEditor);
$("cancel-edit").addEventListener("click", cancelResultEdit);
$("result-editor-text").addEventListener("input", syncEditedResult);
$("replace-speaker").addEventListener("click", replaceSpeaker);
$("save-result").addEventListener("click", saveResult);
$("meeting-minutes").addEventListener("click", generateMinutes);
$("send-minutes").addEventListener("click", sendMinutesEmail);
$("download-button").addEventListener("click", async (event) => {
  if (!resultDirty) return;
  event.preventDefault();
  if (await saveResult()) window.location.href = $("download-button").href;
});
loadHotwords();
resumeSavedJob();
