(() => {
"use strict";
const note = document.getElementById("normiebench-report-note");
const files = document.getElementById("normiebench-report-files");
if (!note || !files || location.pathname !== "/llama/benchmark-results") return;

async function broker(data) {
  const response = await fetch("/llama/benchmark-control/api", {
    method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)
  });
  const json = await response.json();
  if (!response.ok || !json.ok) throw new Error(json.error || "Report request failed");
  return json;
}

async function refreshReports() {
  try {
    const state = await broker({op:"normiebench-state"});
    note.textContent = state.reports.length ? "Download a report to review the plan, measurements, or local failure details."
      : "No NormieBench reports have been saved yet.";
    files.replaceChildren(...state.reports.map(name => {
      const row = document.createElement("li");
      const download = document.createElement("button");
      download.type = "button";
      download.textContent = name;
      download.onclick = async () => {
        try {
          const result = await broker({op:"normiebench-report", name});
          const url = URL.createObjectURL(new Blob([JSON.stringify(result.report,null,2)+"\n"], {type:"application/json"}));
          const anchor = document.createElement("a");
          anchor.href = url;
          anchor.download = name;
          anchor.click();
          setTimeout(() => URL.revokeObjectURL(url),1000);
        } catch (error) { note.textContent = error.message; }
      };
      row.append(download);
      return row;
    }));
  } catch (error) { note.textContent = error.message; }
}
refreshReports();
})();
