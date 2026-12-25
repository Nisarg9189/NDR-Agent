/** Line icons on a 24-unit grid. The markup is fixed here, never built from data. */
const SHAPES = {
  box: '<path d="M12 2.5 20.5 7v10L12 21.5 3.5 17V7z"/><path d="M3.5 7 12 11.7 20.5 7M12 11.7v9.8"/>',
  chat: '<path d="M4 4h16v12H11l-4 4v-4H4z"/>',
  chats: '<path d="M4 4h16v12H11l-4 4v-4H4z"/><path d="M8.5 10h.01M12 10h.01M15.5 10h.01"/>',
  bars: '<path d="M5 20v-6M12 20V9M19 20V4" stroke-width="3.4"/>',
  exit: '<path d="M9 3H4v18h5M9 12h12M17 8l4 4-4 4"/>',
  check: '<circle cx="12" cy="12" r="9.5"/><path d="m7.5 12.3 3 3 6-6.3"/>',
  tick: '<path d="m4 12.500 5.500 5.500L20 6.500"/>',
  clock: '<circle cx="12" cy="12" r="9.5"/><path d="M12 6.5V12l3.5 2.5"/>',
  person: '<circle cx="12" cy="7.5" r="4"/><path d="M4.5 21v-2a5 5 0 0 1 5-5h5a5 5 0 0 1 5 5v2z"/>',
  coins:
    '<ellipse cx="14.5" cy="5.5" rx="7" ry="2.8"/><path d="M7.5 5.5v3.8M21.5 5.5v9.6c0 1.2-2 2.2-4.7 2.6M21.5 10.3c0 1.2-2 2.2-4.7 2.6"/><ellipse cx="9" cy="12" rx="7" ry="2.8"/><path d="M2 12v7c0 1.6 3.1 2.8 7 2.8s7-1.2 7-2.8v-7M2 15.5c0 1.6 3.1 2.8 7 2.8s7-1.2 7-2.8"/>',
  mail: '<rect x="3" y="5" width="18" height="14" rx="2"/><path d="m3.500 7 8.500 6 8.500-6"/>',
  search: '<circle cx="10.5" cy="10.5" r="7"/><path d="m16 16 5.5 5.5"/>',
  plus: '<path d="M12 4v16M4 12h16"/>',
  copy: '<rect x="8" y="8" width="12.5" height="13" rx="2"/><path d="M16 8V5a2 2 0 0 0-2-2H5.500a2 2 0 0 0-2 2v9a2 2 0 0 0 2 2H8"/>',
  open: '<path d="M11 4H4v16h16v-7M14.500 3.500h6v6M20 4l-9.500 9.500"/>',
  close: '<path d="m5 5 14 14M19 5 5 19"/>',
  bell: '<path d="M18 9.500a6 6 0 0 0-12 0c0 6-2.500 7.500-2.500 7.500h17S18 15.500 18 9.500M10 20.500a2.200 2.200 0 0 0 4 0"/>',
  down: '<path d="m5 9 7 7 7-7"/>',
  lock: '<rect x="4.500" y="10.500" width="15" height="11" rx="2"/><path d="M8 10.500V7a4 4 0 0 1 8 0v3.500"/>',
  send: '<path d="M3 4.500 21.500 12 3 19.500l3-7.500zM6 12h7"/>',
  eye: '<path d="M2 12s3.600-6.500 10-6.500S22 12 22 12s-3.600 6.500-10 6.500S2 12 2 12"/><circle cx="12" cy="12" r="3"/>',
  tag: '<path d="M3 3h9l9.500 9.500-9 9L3 12z"/><circle cx="7.700" cy="7.700" r="1.400"/>',
  help: '<circle cx="12" cy="12" r="9.5"/><path d="M9.3 9.4a2.7 2.7 0 1 1 3.900 2.500c-.8.400-1.200.9-1.200 1.800M12 16.900h.01"/>',
  report: '<path d="M4 2.500h11l5.500 5.500v11a2.500 2.500 0 0 1-2.500 2.500H6A2.500 2.500 0 0 1 3.500 19V3z"/><path d="M8 17v-3M12 17V9.500M16 17v-5"/>',
} as const;

export type Icon = keyof typeof SHAPES;

export function icon(name: Icon, className = ""): SVGSVGElement {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("class", `icon ${className}`);
  svg.setAttribute("aria-hidden", "true");
  svg.innerHTML = SHAPES[name];
  return svg;
}
