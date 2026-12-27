// Coral Sea (Aquarium). The 3D fish rigs were rendered at nine phases of
// the tail beat and 23 angles of a turn. See aquarium-credits.html for sources.
(() => {
    'use strict';

    const main = document.querySelector('main');
    // Without the reef stylesheet the canvases would displace the entire page.
    if (getComputedStyle(main).position === 'static') return;
    const profile = main.querySelector('.profile');
    const bed = main.querySelector('.seabed');
    const toggle = document.querySelector('.reef-toggle');
    const motion = matchMedia('(prefers-reduced-motion: reduce)');
    const reef = document.createElement('div');
    const mask = document.createElement('canvas');
    const shade = mask.getContext('2d');
    if (!shade || !window.ResizeObserver || !window.IntersectionObserver) return;

    reef.className = 'reef';
    mask.className = 'reef-mask';
    reef.setAttribute('aria-hidden', 'true');
    mask.setAttribute('aria-hidden', 'true');
    main.prepend(reef, mask);

    const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
    const { sin, cos, PI } = Math;
    let width, height, left, right, narrow, floor, bedHeight;
    let enabled = !motion.matches, inView = false, frame = 0, previous = 0, time = 0;
    let tap, pointer, profileTop;
    const content = [];

    // This canvas scrolls with the page. Its opaque cores protect actual lines,
    // including wrapped links. The soft fringe leaves space between paragraphs.
    function layout() {
        const box = profile.getBoundingClientRect();
        width = document.documentElement.clientWidth;
        floor = box.height;
        bedHeight = bed.getBoundingClientRect().height;
        height = floor + bedHeight;
        left = box.left;
        right = box.right;
        narrow = width <= 980;
        profileTop = box.top + window.scrollY;
        content.length = 0;
        // Both layers are in page coordinates. Scrolling never moves an
        // animal relative to the paragraph, click or reef beside it.
        reef.style.top = mask.style.top = profile.offsetTop + 'px';
        mask.style.height = box.height + 'px';
        mask.width = Math.ceil(width / 2);
        mask.height = Math.ceil(box.height / 2);
        shade.scale(mask.width / width, mask.height / box.height);
        shade.fillStyle = shade.shadowColor = '#fff';
        shade.shadowBlur = narrow ? 5 : 11;
        const pad = narrow ? 4 : 9;
        const protect = r => {
            if (!r.width || !r.height) return;
            content.push({left: r.left, right: r.right, top: r.top - box.top, bottom: r.bottom - box.top});
            shade.fillRect(r.left - pad, r.top - box.top - pad,
                r.width + 2 * pad, r.height + 2 * pad);
        };
        const text = document.createTreeWalker(profile, NodeFilter.SHOW_TEXT);
        const range = document.createRange();
        while (text.nextNode()) {
            if (!text.currentNode.textContent.trim()) continue;
            range.selectNodeContents(text.currentNode);
            for (const rect of range.getClientRects()) protect(rect);
        }
        for (const item of profile.querySelectorAll('img, svg')) protect(item.getBoundingClientRect());
        for (const fish of school) {
            const scale = narrow ? clamp(width / 1440, 0.4, 0.61) : clamp(width / 1440, 0.78, 1.16);
            fish.size = fish.length * (fish.zone === 'bed' ? Math.max(0.60, scale) : scale);
            fish.canvas.style.width = fish.size + 'px';
            fish.canvas.style.opacity = 0;
            fish.ready = false;
        }
        tap = pointer = null;
    }

    // Fade the whole animal before its nose or tail reaches a line. The
    // underlying mask also protects the text when scrolling between frames.
    function visibility(fish) {
        const x = fish.x, y = fish.y;
        const reach = fish.size * (narrow ? 0.43 : 0.62);
        let distance = reach;
        for (const r of content) {
            const dy = Math.max(r.top - y, y - r.bottom, 0) * 1.55;
            if (dy >= distance) continue;
            const dx = Math.max(r.left - x, x - r.right, 0);
            if (dx < distance) distance = Math.min(distance, Math.hypot(dx, dy));
        }
        const t = distance / reach;
        return t * t * (3 - 2 * t);
    }

    // Keep the original population: a clownfish pair, three damselfish and
    // one of each other species. Depth is measured down the article or the bed.
    const residents = [
        // species     zone      depth  length  opacity  phase   orbit  beat
        ['blue',      'right',  0.055,   108,    0.44,   2.74,  0.153,  1.32],
        ['yellow',    'left',   0.112,    74,    0.48,   2.61,  0.207,  1.57],
        ['clown',     'right',  0.175,    77,    0.45,  -0.24,  0.205,  2.20],
        ['clown',     'right',  0.193,    55,    0.34,   0.33,  0.205,  2.56],
        ['foxface',   'right',  0.265,    99,    0.42,   2.02,  0.124,  1.13],
        ['flame',     'left',   0.324,    61,    0.36,  -0.35,  0.225,  2.09],
        ['regal',     'right',  0.383,    90,    0.43,   0.51,  0.171,  1.56],
        ['damsel',    'right',  0.446,    55,    0.40,   1.98,  0.219,  2.68],
        ['damsel',    'right',  0.459,    47,    0.34,   2.45,  0.219,  2.81],
        ['damsel',    'right',  0.474,    42,    0.29,   2.86,  0.219,  2.97],
        ['threadfin', 'left',   0.537,    81,    0.44,   0.19,  0.164,  1.32],
        ['powder',    'right',  0.620,    92,    0.43,   3.62,  0.178,  1.29],
        ['copper',    'right',  0.712,    78,    0.44,   0.34,  0.193,  1.58],
        ['naso',      'left',   0.804,    84,    0.34,  -0.08,  0.177,  1.39],
        ['banner',    'right',  0.919,   116,    0.39,   2.72,  0.169,  1.29],
        ['sailfin',   'bed',    0.118,    94,    0.67,   0.42,  0.128,  1.30],
        ['watchman',  'bed',    0.896,    88,    0.86,   0.98,  0.179,  1.78],
        ['randall',   'bed',    0.910,    98,    0.85,   3.87,  0.193,  2.09]
    ];
    const school = residents.map(([species, zone, depth, length, alpha, start, rate, beat], id) => {
        const canvas = document.createElement('canvas');
        canvas.width = 96;
        canvas.height = species === 'sailfin' ? 128 : 80;
        canvas.dataset.species = species;
        reef.append(canvas);
        return {species, zone, depth, length, alpha, start, rate, beat, id, canvas,
            ctx: canvas.getContext('2d'), phase: id * 2.4, tile: -1};
    });

    function cruise(f, t) {
        const a = f.start + t * f.rate * (narrow ? 1.5 : 1) + 0.13 * sin(t * 0.52);
        if (f.zone === 'bed') {
            if (f.species === 'sailfin') {
                return [width * (0.56 + 0.152 * sin(a)), floor + bedHeight * (f.depth + 0.098 * sin(1.44 * a))];
            }
            // Gobies dart short distances above separate patches of sand.
            const home = f.species === 'watchman' ? 0.24 : 0.77;
            const lift = Math.max(0, sin(2.8 * a)) ** 4;
            return [width * home + Math.min(90, width * 0.105) * sin(a),
                floor + bedHeight * (f.depth - 0.093 * lift) + 2 * sin(5 * a)];
        }
        const onLeft = f.zone === 'left';
        const gap = onLeft ? left : width - right;
        const group = f.species === 'clown' || f.species === 'damsel';
        const offset = narrow
            ? Math.max(f.size * 0.56, gap * 0.57) + (0.30 - 0.39 * sin(a)) * Math.max(gap, 44)
            : gap * (0.5 + (group ? 0.33 : 0.41) * sin(a));
        const drift = (group ? 34 : 58) * sin(t * 0.156 + (group ? 0.55 : f.start))
            + 6 * sin(t * 0.48 + f.start);
        return [onLeft ? offset : width - offset, floor * f.depth + drift];
    }

    const maps = new Map();
    function paint(f, pull) {
        if (!maps.has(f.species)) {
            const atlas = new Image();
            atlas.decoding = 'async';
            atlas.src = 'images/reef-' + f.species + '.webp';
            maps.set(f.species, atlas);
        }
        const atlas = maps.get(f.species);
        if (!atlas.complete || !atlas.naturalWidth) return;
        const col = Math.floor(f.phase) % 9;
        const row = Math.round(22 * f.yaw / PI);
        const tile = row * 9 + col;
        const {width: w, height: h} = f.canvas;
        if (f.tile !== tile) {
            f.ctx.clearRect(0, 0, w, h);
            f.ctx.drawImage(atlas, col * w, row * h, w, h, 0, 0, w, h);
            f.tile = tile;
        }
        const tilt = -cos(f.yaw) * clamp(f.vy / 60, -0.38, 0.38);
        const scale = 0.95 + 0.065 * sin(time * 0.27 + f.start);
        f.canvas.style.opacity = Math.min(1, (f.alpha * scale + pull * 0.16) * visibility(f));
        f.canvas.style.transform = `translate3d(${f.x - f.size / 2}px,${f.y - f.size * h / (2 * w)}px,0) rotate(${tilt}rad) scale(${scale})`;
    }

    function swim(f, dt, top, bottom) {
        let [x, y] = cruise(f, time);
        if (!f.ready) {
            f.x = x;
            f.y = y;
            f.yaw = cruise(f, time + 0.15)[0] < x ? 0 : PI;
            f.vx = 0;
            f.vy = 0;
            f.ready = true;
        }
        // A single tap replaces the last one. Fish slow near the target and
        // give one another room before gradually drifting back to their paths.
        const age = tap ? time - tap.time : Infinity;
        const visit = age < 7 && tap.near.has(f);
        const hover = pointer && time - pointer.time < 2.5 &&
            Math.hypot(f.x - pointer.x, f.y - pointer.y) < 155;
        const target = visit ? tap : hover ? pointer : null;
        let pull = 0;
        if (target) {
            pull = visit ? clamp((7 - age) / 2.5, 0, 1) : 0.4 * clamp(2.5 - (time - pointer.time), 0, 1);
            if (f.zone === 'bed' && f.species !== 'sailfin') pull *= 0.42;
            const radius = f.size * 0.48;
            const angle = f.id * 2.4 + time * 0.57;
            x += (target.x + cos(angle) * radius - x) * pull;
            y += (target.y + sin(angle) * radius - y) * pull;
        }
        for (const other of school) {
            if (other === f || !other.ready) continue;
            const dx = f.x - other.x, dy = f.y - other.y;
            const distance = Math.hypot(dx, dy) || 1;
            const space = Math.max(0, (f.size + other.size) * 0.46 - distance);
            x += space * dx / distance;
            y += space * dy / distance;
        }
        const dx = clamp(x, f.size * 0.47, width - f.size * 0.47) - f.x;
        const dy = clamp(y, f.size * 0.55, height - f.size * 0.32) - f.y;
        const speed = Math.min(1.55, (58 + 92 * pull) / Math.max(1, Math.hypot(dx, dy)));
        const yaw = Math.acos(clamp(-dx / (narrow ? 2.1 : 8), -0.997, 0.997));
        const rate = (2.55 + 1.7 * pull) * dt;
        f.yaw += clamp(yaw - f.yaw, -rate, rate);
        const facing = -cos(f.yaw);
        const thrust = Math.max(0, dx * Math.sign(facing)) * speed;
        const response = 1 - Math.exp(-7 * dt);
        f.vx += (facing * thrust - f.vx) * response;
        f.vy += (dy * speed - f.vy) * response;
        f.x += f.vx * dt;
        f.y += f.vy * dt;
        const effort = Math.min(1, Math.hypot(f.vx, f.vy) / 90);
        f.phase += dt * 9 * f.beat * (0.67 + 0.66 * effort);
        // Only load and redraw the species approaching the visible part of the page.
        if (f.y >= top && f.y <= bottom) paint(f, pull);
        else if (f.canvas.style.opacity !== '0') f.canvas.style.opacity = 0;
    }

    function animate(now) {
        frame = requestAnimationFrame(animate);
        const elapsed = now - previous;
        if (elapsed < 1000 / 32) return;
        const dt = Math.min(elapsed / 1000, 0.065);
        previous = now;
        time += dt;
        const top = window.scrollY - profileTop;
        const bottom = top + window.innerHeight;
        for (const fish of school) swim(fish, dt, top - 180, bottom + 180);
    }

    function update() {
        reef.hidden = !enabled;
        mask.hidden = !enabled;
        toggle.textContent = enabled ? 'Hide fish' : 'Show fish';
        const running = enabled && inView && !document.hidden;
        if (running && !frame) {
            previous = performance.now();
            frame = requestAnimationFrame(animate);
        } else if (!running && frame) {
            cancelAnimationFrame(frame);
            frame = 0;
            tap = pointer = null;
            reef.querySelectorAll('i').forEach(node => node.remove());
        }
    }

    function inWater(event) {
        return frame && event.target.closest('main') &&
            !event.target.closest('.front, a, button, img') && event.clientY >= 64;
    }
    document.addEventListener('pointermove', event => {
        if (event.pointerType === 'mouse' && !event.buttons) {
            pointer = inWater(event) ? {x: event.pageX, y: event.pageY - profileTop, time} : null;
        }
    }, {passive: true});
    document.addEventListener('click', event => {
        if (!inWater(event) || window.getSelection()?.isCollapsed === false || event.button !== 0) return;
        const x = event.pageX, y = event.pageY - profileTop;
        const near = new Set(school.filter(f => f.ready && Math.hypot(f.x - x, f.y - y) < (narrow ? 340 : 450)));
        tap = {x, y, time, near};
        const ripple = document.createElement('i');
        ripple.style.left = x + 'px';
        ripple.style.top = y + 'px';
        if (reef.querySelectorAll('i').length >= 3) reef.querySelector('i').remove();
        ripple.addEventListener('animationend', () => ripple.remove(), {once: true});
        reef.append(ripple);
    }, {passive: true});

    toggle.hidden = false;
    toggle.addEventListener('click', () => { enabled = !enabled; update(); });
    motion.addEventListener('change', () => { enabled = !motion.matches; update(); });
    document.addEventListener('visibilitychange', update);
    const observer = new ResizeObserver(layout);
    observer.observe(main);
    observer.observe(profile);
    observer.observe(bed);
    new IntersectionObserver(([entry]) => {
        inView = entry.isIntersecting;
        update();
    }, {rootMargin: '-64px 0px -1px'}).observe(reef);
    layout();
    update();
})();
