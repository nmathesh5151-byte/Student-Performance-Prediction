/* charts.js - draws the two Chart.js charts on the home page.
   Data comes from the JSON block with id="page-data" in index.html. */

(function () {
    "use strict";

    var PASS_COLOR = "#17784a";
    var FAIL_COLOR = "#b8322a";
    var BLUE = "#1f5f8b";
    var AMBER = "#c77d0a";

    // Read the data safely; fall back to empty data if anything is wrong
    var data = { estimate: null, subjects: [], recent: [], pass_mark: 40 };
    try {
        data = JSON.parse(document.getElementById("page-data").textContent);
    } catch (e) { /* keep empty defaults */ }

    function show(id) { var el = document.getElementById(id); if (el) { el.hidden = false; } }
    function hide(id) { var el = document.getElementById(id); if (el) { el.hidden = true; } }
    function fail(canvasId, emptyId, message) {
        // Hide the canvas and show a friendly message instead
        var canvas = document.getElementById(canvasId);
        if (canvas) { canvas.style.display = "none"; }
        var msg = document.getElementById(emptyId);
        if (msg) { msg.textContent = message; msg.hidden = false; }
    }

    // If Chart.js did not load, say so instead of leaving blank boxes
    if (typeof Chart === "undefined") {
        fail("inputsChart", "inputsEmpty", "Charts are unavailable (Chart.js could not be loaded).");
        fail("trendChart", "trendEmpty", "Charts are unavailable (Chart.js could not be loaded).");
        fail("subjectChart", "subjectEmpty", "Charts are unavailable (Chart.js could not be loaded).");
        return;
    }

    Chart.defaults.font.family = '"Segoe UI", system-ui, sans-serif';
    Chart.defaults.color = "#5b6878";

    // Keep a number inside 0..100
    function clamp(n) { return Math.max(0, Math.min(100, Number(n) || 0)); }

    /* ---------- Chart 0: subject-wise marks (actual vs estimate) ---------- */
    var rows = Array.isArray(data.subjects) ? data.subjects : [];
    var hasActual = rows.some(function (r) { return r.actual !== null && r.actual !== undefined; });
    var hasEstimate = rows.some(function (r) { return r.estimate !== null && r.estimate !== undefined; });
    if (rows.length > 0 && (hasActual || hasEstimate)) {
        var passLine = Number(data.pass_mark) || 40;
        var subjectDatasets = [];
        if (hasActual) {
            subjectDatasets.push({
                type: "bar", label: "Actual marks (entered)",
                data: rows.map(function (r) { return r.actual === null ? null : clamp(r.actual); }),
                backgroundColor: BLUE, borderColor: BLUE, borderWidth: 2, maxBarThickness: 60
            });
        }
        if (hasEstimate) {
            // Estimates look different on purpose: light fill + dashed outline
            subjectDatasets.push({
                type: "bar", label: "ML estimate (predicted)",
                data: rows.map(function (r) { return r.estimate === null ? null : clamp(r.estimate); }),
                backgroundColor: "rgba(199,125,10,0.25)", borderColor: AMBER,
                borderWidth: 2, borderDash: [5, 4], maxBarThickness: 60
            });
        }
        subjectDatasets.push({
            type: "line", label: "Pass mark (" + passLine + ")",
            data: rows.map(function () { return passLine; }),
            borderColor: "#5b6878", borderDash: [6, 6], pointRadius: 0, borderWidth: 2
        });
        new Chart(document.getElementById("subjectChart"), {
            data: { labels: rows.map(function (r) { return r.label; }), datasets: subjectDatasets },
            options: {
                responsive: true, maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: { y: { min: 0, max: 100, title: { display: true, text: "Marks (out of 100)" } } }
            }
        });
        hide("subjectEmpty");
    } else {
        fail("subjectChart", "subjectEmpty", "Enter actual marks (or train the subject model) to see this chart.");
    }

    /* ---------- Chart 1: this prediction ---------- */
    var p = data.estimate;
    if (p && isFinite(p.attendance) && isFinite(p.study_hours) && isFinite(p.marks)) {
        var resultColor = p.result === "PASS" ? PASS_COLOR : FAIL_COLOR;

        // Each bar is its own dataset so study hours can use a different axis
        new Chart(document.getElementById("inputsChart"), {
            type: "bar",
            data: {
                labels: ["Attendance (%)", "Study hours per day", "Estimated marks"],
                datasets: [
                    { label: "Attendance (%)", data: [clamp(p.attendance), null, null],
                      backgroundColor: BLUE, yAxisID: "y", grouped: false, maxBarThickness: 70 },
                    { label: "Study hours per day", data: [null, p.study_hours, null],
                      backgroundColor: AMBER, yAxisID: "y1", grouped: false, maxBarThickness: 70 },
                    { label: "Estimated marks", data: [null, null, clamp(p.marks)],
                      backgroundColor: resultColor, yAxisID: "y", grouped: false, maxBarThickness: 70 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { display: false } },
                scales: {
                    y:  { min: 0, max: 100, position: "left",
                          title: { display: true, text: "Percent / marks (0-100)" } },
                    y1: { min: 0, max: 24, position: "right",
                          grid: { drawOnChartArea: false },
                          title: { display: true, text: "Hours per day (0-24)" } }
                }
            }
        });
        hide("inputsEmpty");
    } else {
        fail("inputsChart", "inputsEmpty", "Analyse a student to see this chart.");
    }

    /* ---------- Chart 2: recent predicted marks ---------- */
    var recent = Array.isArray(data.recent) ? data.recent : [];
    if (recent.length > 0) {
        var passMark = Number(data.pass_mark) || 40;
        var labels = recent.map(function (r) { return "#" + r.id; });
        var marks = recent.map(function (r) { return clamp(r.predicted_marks); });
        var pointColors = recent.map(function (r) { return r.result === "PASS" ? PASS_COLOR : FAIL_COLOR; });

        new Chart(document.getElementById("trendChart"), {
            type: "line",
            data: {
                labels: labels,
                datasets: [
                    { label: "Estimated marks", data: marks, borderColor: BLUE,
                      backgroundColor: BLUE, pointBackgroundColor: pointColors,
                      pointBorderColor: pointColors, pointRadius: 5, tension: 0.25 },
                    { label: "Pass mark (" + passMark + ")", data: marks.map(function () { return passMark; }),
                      borderColor: "#5b6878", borderDash: [6, 6], pointRadius: 0, borderWidth: 2 }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: { legend: { position: "bottom" } },
                scales: {
                    y: { min: 0, max: 100, title: { display: true, text: "Marks" } },
                    x: { title: { display: true, text: "Prediction ID" } }
                }
            }
        });
        hide("trendEmpty");
    } else {
        fail("trendChart", "trendEmpty", "No saved predictions yet.");
    }
})();
