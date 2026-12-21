.pragma library

// Small presentation helpers shared across the UI.

// Convert a QML color to an "rgb(r,g,b)" string (valid in SVG, alpha dropped).
function rgb(c) {
    return "rgb(" + Math.round(c.r * 255) + "," + Math.round(c.g * 255) + "," + Math.round(c.b * 255) + ")";
}

var DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

// Short date/time, e.g. "Thu · 2026-04-23 · 10:44".
function clock(d) {
    function p(n) { return (n < 10 ? "0" : "") + n; }
    return DAYS[d.getDay()] + " · " + d.getFullYear() + "-" + p(d.getMonth() + 1) + "-" + p(d.getDate())
        + " · " + p(d.getHours()) + ":" + p(d.getMinutes());
}
