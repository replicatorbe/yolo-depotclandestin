// Relevé de polygones en coordonnées normalisées (0-1) sur l'image en direct.
(function () {
  const img = document.getElementById("live");
  const svg = document.getElementById("overlay");
  const out = document.getElementById("yaml");
  const pause = document.getElementById("pause");
  const NS = "http://www.w3.org/2000/svg";
  let points = [];

  function kind() {
    return document.querySelector("input[name=kind]:checked").value;
  }

  function poly(pts, cls) {
    const p = document.createElementNS(NS, "polygon");
    p.setAttribute("points", pts.map((q) => q.join(",")).join(" "));
    p.setAttribute("class", cls);
    svg.appendChild(p);
  }

  function draw() {
    svg.innerHTML = "";
    (window.CURRENT_ZONES || []).forEach((z) => poly(z.points, "current " + z.kind));
    if (points.length) poly(points, "drawing " + kind());
    points.forEach(([x, y]) => {
      const c = document.createElementNS(NS, "circle");
      c.setAttribute("cx", x);
      c.setAttribute("cy", y);
      c.setAttribute("r", 0.006);
      svg.appendChild(c);
    });
    const pts = points.map(([x, y]) => `[${x.toFixed(3)}, ${y.toFixed(3)}]`).join(", ");
    out.textContent = points.length >= 3
      ? `- {kind: ${kind()}, points: [${pts}]}`
      : "Posez au moins 3 points.";
  }

  svg.addEventListener("click", (e) => {
    const r = svg.getBoundingClientRect();
    const x = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    const y = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
    points.push([x, y]);
    draw();
  });
  document.getElementById("undo").addEventListener("click", () => { points.pop(); draw(); });
  document.getElementById("reset").addEventListener("click", () => { points = []; draw(); });
  document.querySelectorAll("input[name=kind]").forEach((el) => el.addEventListener("change", draw));

  const base = img.src.split("?")[0];
  setInterval(() => {
    if (!pause.checked) img.src = base + "?t=" + Date.now();
  }, 1000);
  draw();
})();
