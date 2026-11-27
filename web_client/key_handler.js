(function initKeyHandler() {
    console.log(`[KeyHandler] launch(js=) executing, readyState=${document.readyState}`);

    const MAX_WAIT = 15000;
    let waited = 0;
    const POLL = 200;

    // Find key elements via the data-key attribute (works around Gradio shadow DOM limits)
    function findKeyElement(key) {
        // 1. Look up directly by data-key
        let el = document.querySelector(`[data-key="${key}"]`);
        if (el) return el;

        // 2. Walk all key-btn elements and match text content
        const btns = document.querySelectorAll('.key-btn');
        for (const btn of btns) {
            if (btn.textContent.trim() === key) {
                return btn;
            }
        }

        // 3. Search all elements for a data-key attribute (including shadow DOM)
        const allElements = document.querySelectorAll('*');
        for (const elem of allElements) {
            if (elem.getAttribute && elem.getAttribute('data-key') === key) {
                return elem;
            }
        }

        return null;
    }

    // Check whether the HUD exists
    function hasHUD() {
        const wasd = document.querySelector('[data-key-group="wasd"]') ||
                     document.querySelector('#abotworld-key-hud-wasd');
        const ijkl = document.querySelector('[data-key-group="ijkl"]') ||
                     document.querySelector('#abotworld-key-hud-ijkl');
        return !!(wasd && ijkl);
    }

    function tryInit() {
        const container = document.getElementById('key-state-input');
        const tb = container ? container.querySelector('textarea') : null;
        const hudReady = hasHUD();
        const hasW = !!findKeyElement('W');
        const hasI = !!findKeyElement('I');

        console.log(`[KeyHandler] tryInit waited=${waited}ms container=${!!container} tb=${!!tb} hud=${hudReady} W=${hasW} I=${hasI}`);

        if (!tb || !hudReady || !hasW || !hasI) {
            waited += POLL;
            if (waited < MAX_WAIT) {
                setTimeout(tryInit, POLL);
            } else {
                console.error(`[KeyHandler] DOM not ready after ${MAX_WAIT}ms, giving up.`);
                // Install keyboard listeners even if the HUD was not found
                if (tb) {
                    console.log('[KeyHandler] Forcing setup without HUD...');
                    setup(tb);
                }
            }
            return;
        }
        console.log(`[KeyHandler] DOM ready after ${waited}ms, setting up...`);
        setup(tb);
    }

    function setup(tb) {
        const DEBUG = false;
        const log = (...args) => { if (DEBUG) console.log('[KeyHandler]', ...args); };

        // Normalize to the names the backend pipeline.set_act() / ActionConditions use
        const HUD_KEYS = ['W', 'A', 'S', 'D', 'I', 'J', 'K', 'L'];
        const KEYS = new Set([...HUD_KEYS, 'Ctrl', 'Shift', 'Space', 'Alt']);
        const BODY_KEYS = {CONTROL: 'Ctrl', SHIFT: 'Shift', ' ': 'Space', ALT: 'Alt'};
        const MOUSE_KEYS = {0: 'MouseLeft', 2: 'MouseRight'};
        const CUSTOM_PREFIX = 'CUSTOM:';

        // Arrow keys → IJKL mapping
        const ARROW_MAP = {
            'ARROWUP': 'I',
            'ARROWDOWN': 'K',
            'ARROWLEFT': 'J',
            'ARROWRIGHT': 'L',
        };

        // Conflict groups: keys in a group are mutually exclusive; the most recently pressed key wins
        const CONFLICT_GROUPS = [
            ['W', 'S'],  // forward/back
            ['A', 'D'],  // left/right
            ['I', 'K'],  // look up/down
            ['J', 'L'],  // look left/right
        ];

        // ── Input sources (kept separate; unioned when sent so none clobbers another) ──
        const keyboardKeys = new Set();    // keyboard holds (incl. custom-move keys as CUSTOM:<id>)
        const mouseKeys = new Set();       // MouseLeft / MouseRight held in the live view
        const mouseLookKeys = new Set();   // I/J/K/L produced by right-drag mouse look
        const gamepadKeys = new Set();     // tokens produced by bound gamepad inputs
        const uiActionTokens = new Set();  // on-screen custom-move buttons being held
        const activatedKeys = new Set();   // presses since the last send (one-shot, not yet consumed)
        const pressTime = {};              // timestamp (ms) of the last press for each token
        let throttleTimer = null;
        let lastSentPressed = null;
        let sendSeq = 0;

        // Mouse look state (right-drag → I/J/K/L, the model's only camera channels)
        let rightButtonHeld = false;
        let lookAccX = 0;
        let lookAccY = 0;
        let lookLingerTimer = null;
        const LOOK_PIXELS = 8;
        const LOOK_LINGER_MS = 280;

        // Custom moves (synced from #fe-custom-actions-data rendered by app.py)
        let customActions = [];   // [{id, name, mode, key, token}]
        let customKeyMap = {};    // 'E' -> 'CUSTOM:spin_attack'
        let customTokens = new Set();
        let customDataRaw = null;
        let onCustomActionsChanged = () => {};

        // Use native setter to bypass Svelte's reactive DOM interception
        const nativeSetter = Object.getOwnPropertyDescriptor(
            window.HTMLTextAreaElement.prototype, 'value'
        ).set;

        const unionPressed = () => new Set([
            ...keyboardKeys, ...mouseKeys, ...mouseLookKeys, ...gamepadKeys, ...uiActionTokens,
        ]);

        // Keep only the most recently pressed key in each conflict group
        const resolveConflicts = (keys) => {
            const resolved = new Set(keys);
            CONFLICT_GROUPS.forEach((group) => {
                const held = group.filter((k) => resolved.has(k));
                if (held.length < 2) return;
                const winner = held.reduce((a, b) => (pressTime[a] || 0) >= (pressTime[b] || 0) ? a : b);
                held.forEach((k) => {
                    if (k !== winner) resolved.delete(k);
                });
            });
            return resolved;
        };

        const hudCache = {};
        const hudElement = (k) => {
            const cached = hudCache[k];
            if (cached && cached.isConnected) return cached;
            const el = findKeyElement(k);
            if (el) hudCache[k] = el;
            return el;
        };

        const updateHUD = () => {
            const active = unionPressed();
            HUD_KEYS.forEach((k) => {
                const el = hudElement(k);
                if (!el) return;
                if (active.has(k)) {
                    el.classList.remove('releasing');
                    el.classList.add('active');
                } else if (el.classList.contains('active')) {
                    el.classList.remove('active');
                    el.classList.add('releasing');
                    setTimeout(() => { el.classList.remove('releasing'); }, 200);
                }
            });
            document.querySelectorAll('[data-custom-action-id]').forEach((btn) => {
                btn.classList.toggle('active', active.has(CUSTOM_PREFIX + btn.dataset.customActionId));
            });
        };

        // Only push to #key-state-input when the held set changes or there is a new press.
        const sendKeys = () => {
            const pressed = resolveConflicts(unionPressed());
            const activated = resolveConflicts(activatedKeys);
            const pressedSig = Array.from(pressed).sort().join('|');
            if (activated.size === 0 && pressedSig === lastSentPressed) return;
            lastSentPressed = pressedSig;
            sendSeq += 1;
            const payload = JSON.stringify({
                pressed: Array.from(pressed),
                activated: Array.from(activated),
                seq: sendSeq,  // keeps back-to-back identical taps distinct for Gradio .change
            });
            log(`sendKeys payload=${payload}`);
            activatedKeys.clear();
            nativeSetter.call(tb, payload);
            tb.dispatchEvent(new Event('input', { bubbles: true }));
        };

        const triggerSend = () => {
            if (throttleTimer) return;
            throttleTimer = setTimeout(() => {
                throttleTimer = null;
                sendKeys();
            }, 50);
        };

        const press = (set, token) => {
            if (set.has(token)) return false;
            set.add(token);
            activatedKeys.add(token);
            pressTime[token] = Date.now();
            return true;
        };

        /** Do not capture game keys when focus is in these elements; #key-state-input is an exception (hidden sync box) */
        function isGameKeysBlockedTarget(el) {
            if (!el || el.nodeType !== Node.ELEMENT_NODE) return false;
            if (el.closest && el.closest('#key-state-input')) return false;
            if (el.isContentEditable) return true;
            const tag = el.tagName;
            if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
            if (tag === 'INPUT') {
                const type = (el.type || '').toLowerCase();
                const nonText = new Set([
                    'button', 'checkbox', 'radio', 'submit', 'reset',
                    'file', 'hidden', 'color', 'range', 'image',
                ]);
                return !nonText.has(type);
            }
            return false;
        }

        // Resolve a keyboard event to a token: built-in key, or CUSTOM:<id> for a custom-move key.
        const keyTokenFromEvent = (e) => {
            const raw = (e.key || '').toUpperCase();
            const mapped = ARROW_MAP[raw] || BODY_KEYS[raw];
            if (mapped) return mapped;
            if (KEYS.has(raw)) return raw;
            // Physical code so Shift+1 still means '1' and layouts don't matter for custom keys.
            const code = e.code || '';
            let name = '';
            if (code.startsWith('Key')) name = code.slice(3);
            else if (code.startsWith('Digit')) name = code.slice(5);
            else if (/^Numpad\d$/.test(code)) name = code.slice(6);
            else if (raw.length === 1) name = raw;
            return customKeyMap[name.toUpperCase()] || null;
        };

        const clearTokensFrom = (set, predicate) => {
            let changed = false;
            Array.from(set).forEach((t) => { if (predicate(t)) { set.delete(t); changed = true; } });
            return changed;
        };

        const resetMouseLookState = () => {
            rightButtonHeld = false;
            mouseLookKeys.clear();
            lookAccX = 0;
            lookAccY = 0;
            if (lookLingerTimer) {
                clearTimeout(lookLingerTimer);
                lookLingerTimer = null;
            }
            if (document.pointerLockElement) {
                try { document.exitPointerLock(); } catch (err) { /* ignore */ }
            }
        };

        const clearAllTrackedKeys = (reason) => {
            if (unionPressed().size === 0 && activatedKeys.size === 0 && !rightButtonHeld) return;
            log(`clearing tracked keys, reason=${reason}`);
            keyboardKeys.clear();
            mouseKeys.clear();
            gamepadKeys.clear();
            uiActionTokens.clear();
            activatedKeys.clear();
            resetMouseLookState();
            updateHUD();
            triggerSend();
        };

        document.addEventListener('focusin', (e) => {
            if (!isGameKeysBlockedTarget(e.target)) return;
            if (keyboardKeys.size === 0) return;
            keyboardKeys.clear();
            activatedKeys.clear();
            updateHUD();
            triggerSend();
        });

        document.addEventListener('keydown', (e) => {
            if (isGameKeysBlockedTarget(e.target)) return;
            const raw = (e.key || '').toUpperCase();
            const key = keyTokenFromEvent(e);
            if (e.metaKey || (e.ctrlKey && e.altKey && raw === 'D')) {
                if (key && keyboardKeys.delete(key)) {
                    activatedKeys.delete(key);
                    updateHUD();
                    triggerSend();
                }
                return;
            }
            if (!key || e.repeat) return;
            e.preventDefault();
            if (press(keyboardKeys, key)) {
                updateHUD();
                triggerSend();
            }
        });

        document.addEventListener('keyup', (e) => {
            if (isGameKeysBlockedTarget(e.target)) return;
            const key = keyTokenFromEvent(e);
            if (!key) return;
            // Keep pressTime so the opposite key still works after keyup (releasing does not change the winner)
            if (keyboardKeys.delete(key)) {
                updateHUD();
                triggerSend();
            }
        });

        const eventTargetEl = (ev) => {
            let t = ev && ev.target;
            if (t && t.nodeType !== Node.ELEMENT_NODE) t = t.parentElement;
            return (t && t.nodeType === Node.ELEMENT_NODE) ? t : null;
        };

        const viewRoot = () => (
            document.getElementById('abot-world-view') ||
            document.querySelector('.fe-video-fixed')
        );

        const isInLiveView = (ev) => {
            const el = eventTargetEl(ev);
            if (el && el.closest && el.closest(
                '#live-event-input, #live-event-send-btn, #live-event-clear-btn, #live-event-hold, '
                + '#live-world-input, #live-world-apply-btn, #live-world-reset-btn, '
                + '#iris-fullscreen-btn, .iris-live-event-row, .iris-live-world-row, '
                + '.iris-live-bars, .iris-live-bar-label, .iris-live-event-status, .iris-live-world-status, '
                + '.iris-fullscreen-btn-wrap, #iris-side-controls, .iris-side-controls, #iris-loading-panel'
            )) return false;
            if (el && el.closest && el.closest(
                '#abot-world-view, .fe-video-fixed, #iris-viewport-wrap, .fe-viewport-frame'
            )) return true;
            // Pointer-lock events may target the locked element or the document itself.
            if (document.pointerLockElement && (rightButtonHeld || ((ev.buttons || 0) & 2))) return true;
            return false;
        };

        const tryPointerLock = (el) => {
            if (!el || typeof el.requestPointerLock !== 'function') return;
            if (document.pointerLockElement === el) return;
            try {
                const result = el.requestPointerLock({ unadjustedMovement: true });
                if (result && typeof result.catch === 'function') {
                    result.catch(() => {
                        try { el.requestPointerLock(); } catch (err) { /* ignore */ }
                    });
                }
            } catch (err) {
                try { el.requestPointerLock(); } catch (err2) { /* ignore */ }
            }
        };

        const applyMouseLook = (dx, dy) => {
            lookAccX += dx;
            lookAccY += dy;
            const next = new Set();
            if (lookAccX <= -LOOK_PIXELS) next.add('J');
            if (lookAccX >= LOOK_PIXELS) next.add('L');
            if (lookAccY <= -LOOK_PIXELS) next.add('I');
            if (lookAccY >= LOOK_PIXELS) next.add('K');
            let changed = false;
            if (next.size !== mouseLookKeys.size || [...next].some((k) => !mouseLookKeys.has(k))) {
                next.forEach((k) => { if (!mouseLookKeys.has(k)) pressTime[k] = Date.now(); });
                mouseLookKeys.clear();
                next.forEach((k) => mouseLookKeys.add(k));
                changed = true;
            }
            if (lookLingerTimer) clearTimeout(lookLingerTimer);
            lookLingerTimer = setTimeout(() => {
                lookLingerTimer = null;
                lookAccX = 0;
                lookAccY = 0;
                if (mouseLookKeys.size === 0) return;
                mouseLookKeys.clear();
                updateHUD();
                triggerSend();
            }, LOOK_LINGER_MS);
            return changed;
        };

        // Capture phase: Gradio 6 wraps the live view in a <button>, and a missed
        // bubble (or a text-node target) used to drop right-click entirely.
        // Right-click hold still sends MouseRight (aim caption); dragging maps to IJKL look.
        document.addEventListener('mousedown', (e) => {
            const key = MOUSE_KEYS[e.button];
            if (!key || !isInLiveView(e)) return;
            e.preventDefault();
            press(mouseKeys, key);
            if (e.button === 2) {
                rightButtonHeld = true;
                tryPointerLock(viewRoot());
            }
            updateHUD();
            triggerSend();
        }, true);

        document.addEventListener('mouseup', (e) => {
            const key = MOUSE_KEYS[e.button];
            let changed = false;
            if (key && mouseKeys.delete(key)) changed = true;
            if (e.button === 2) {
                rightButtonHeld = false;
                if (mouseLookKeys.size) {
                    mouseLookKeys.clear();
                    changed = true;
                }
                lookAccX = 0;
                lookAccY = 0;
                if (lookLingerTimer) {
                    clearTimeout(lookLingerTimer);
                    lookLingerTimer = null;
                }
                if (document.pointerLockElement) {
                    try { document.exitPointerLock(); } catch (err) { /* ignore */ }
                }
            }
            if (changed) {
                updateHUD();
                triggerSend();
            }
        }, true);

        document.addEventListener('mousemove', (e) => {
            const rmbDown = rightButtonHeld || ((e.buttons || 0) & 2);
            if (!rmbDown) return;
            if (!rightButtonHeld) {
                rightButtonHeld = true;
                press(mouseKeys, 'MouseRight');
            }
            const dx = e.movementX || 0;
            const dy = e.movementY || 0;
            if (!dx && !dy) return;
            if (applyMouseLook(dx, dy)) {
                updateHUD();
                triggerSend();
            }
        }, true);

        document.addEventListener('contextmenu', (e) => {
            if (isInLiveView(e) || rightButtonHeld) e.preventDefault();
        }, true);

        document.addEventListener('dragstart', (e) => {
            if (isInLiveView(e) || rightButtonHeld) e.preventDefault();
        }, true);

        // ── On-screen custom-move buttons (rendered by app.py, unlimited, event delegation) ──
        let uiPointerToken = null;
        document.addEventListener('pointerdown', (e) => {
            const el = eventTargetEl(e);
            const btn = el && el.closest ? el.closest('[data-custom-action-id]') : null;
            if (!btn || e.button !== 0) return;
            e.preventDefault();
            const token = CUSTOM_PREFIX + btn.dataset.customActionId;
            uiPointerToken = token;
            press(uiActionTokens, token);
            updateHUD();
            triggerSend();
        }, true);
        const releaseUiPointer = () => {
            if (!uiPointerToken) return;
            uiActionTokens.delete(uiPointerToken);
            uiPointerToken = null;
            updateHUD();
            triggerSend();
        };
        document.addEventListener('pointerup', releaseUiPointer, true);
        document.addEventListener('pointercancel', releaseUiPointer, true);

        // ── Custom-move registry sync (app.py re-renders #fe-custom-actions-data on save/delete/preset) ──
        const syncCustomActions = () => {
            const el = document.getElementById('fe-custom-actions-data');
            const raw = el ? (el.getAttribute('data-actions') || '[]') : null;
            if (raw === null || raw === customDataRaw) return;
            customDataRaw = raw;
            let parsed = [];
            try { parsed = JSON.parse(raw); } catch (err) { parsed = []; }
            customActions = Array.isArray(parsed) ? parsed.filter((a) => a && a.id) : [];
            customActions.forEach((a) => { a.token = a.token || (CUSTOM_PREFIX + a.id); });
            customKeyMap = {};
            customActions.forEach((a) => { if (a.key) customKeyMap[String(a.key).toUpperCase()] = a.token; });
            customTokens = new Set(customActions.map((a) => a.token));
            // Drop holds for moves that no longer exist
            const stale = (t) => t.startsWith(CUSTOM_PREFIX) && !customTokens.has(t);
            const changed = [keyboardKeys, gamepadKeys, uiActionTokens]
                .map((s) => clearTokensFrom(s, stale)).some(Boolean);
            log(`custom actions synced: ${customActions.length}`);
            onCustomActionsChanged();
            updateHUD();
            if (changed) triggerSend();
        };

        // ════════════════════════════════════════════════════════════════════
        //  Gamepad: Web Gamepad API + visual input binder
        // ════════════════════════════════════════════════════════════════════
        const GP_BINDINGS_KEY = 'abot_world_gamepad_bindings_v1';
        const GP_SETTINGS_KEY = 'abot_world_gamepad_settings_v1';
        const GP_DEFAULT_SETTINGS = { deadzone: 0.25, enabled: true };
        const GP_DEFAULT_BINDINGS = {
            'LS-Up': 'W', 'LS-Down': 'S', 'LS-Left': 'A', 'LS-Right': 'D',
            'RS-Up': 'I', 'RS-Down': 'K', 'RS-Left': 'J', 'RS-Right': 'L',
            'B0': 'Space',        // A / Cross → Jump
            'B1': 'Alt',          // B / Circle → Roll
            'B2': 'MouseLeft',    // X / Square → Attack
            'B7': 'MouseLeft',    // RT / R2 → Attack
            'B6': 'MouseRight',   // LT / L2 → Aim
            'B10': 'Shift',       // L3 → Run
            'B4': 'Shift',        // LB / L1 → Run
            'B11': 'Ctrl',        // R3 → Crouch
        };
        const CORE_ACTIONS = [
            { group: 'Movement', token: 'W', label: 'Move Forward', hint: 'W' },
            { group: 'Movement', token: 'S', label: 'Move Back', hint: 'S' },
            { group: 'Movement', token: 'A', label: 'Move Left', hint: 'A' },
            { group: 'Movement', token: 'D', label: 'Move Right', hint: 'D' },
            { group: 'Camera Look', token: 'I', label: 'Look Up', hint: 'I' },
            { group: 'Camera Look', token: 'K', label: 'Look Down', hint: 'K' },
            { group: 'Camera Look', token: 'J', label: 'Look Left', hint: 'J' },
            { group: 'Camera Look', token: 'L', label: 'Look Right', hint: 'L' },
            { group: 'Actions', token: 'Shift', label: 'Run', hint: 'Shift' },
            { group: 'Actions', token: 'Ctrl', label: 'Crouch', hint: 'Ctrl' },
            { group: 'Actions', token: 'Space', label: 'Jump', hint: 'Space' },
            { group: 'Actions', token: 'Alt', label: 'Roll', hint: 'Alt' },
            { group: 'Actions', token: 'MouseRight', label: 'Aim', hint: 'MouseRight' },
            { group: 'Actions', token: 'MouseLeft', label: 'Attack', hint: 'MouseLeft' },
        ];
        const CORE_TOKENS = new Set(CORE_ACTIONS.map((a) => a.token));
        const STD_BUTTON_NAMES = {
            0: 'A / Cross', 1: 'B / Circle', 2: 'X / Square', 3: 'Y / Triangle',
            4: 'LB / L1', 5: 'RB / R1', 6: 'LT / L2', 7: 'RT / R2',
            8: 'Back / View', 9: 'Start / Menu', 10: 'L3', 11: 'R3',
            12: 'D-Up', 13: 'D-Down', 14: 'D-Left', 15: 'D-Right', 16: 'Guide',
        };
        const TILE_GROUPS = [
            { title: 'Face Buttons', ids: ['B0', 'B1', 'B2', 'B3'] },
            { title: 'Shoulders & Triggers', ids: ['B4', 'B5', 'B6', 'B7'] },
            { title: 'Center & Stick Clicks', ids: ['B8', 'B9', 'B10', 'B11', 'B16'] },
            { title: 'D-Pad', ids: ['B12', 'B13', 'B14', 'B15'] },
            { title: 'Left Stick', ids: ['LS-Up', 'LS-Down', 'LS-Left', 'LS-Right'] },
            { title: 'Right Stick', ids: ['RS-Up', 'RS-Down', 'RS-Left', 'RS-Right'] },
        ];
        const STANDARD_TILE_IDS = new Set(TILE_GROUPS.flatMap((g) => g.ids));

        const loadJSON = (key, fallback) => {
            try {
                const raw = window.localStorage.getItem(key);
                if (!raw) return fallback;
                const value = JSON.parse(raw);
                return (value && typeof value === 'object') ? value : fallback;
            } catch (err) { return fallback; }
        };
        const saveJSON = (key, value) => {
            try { window.localStorage.setItem(key, JSON.stringify(value)); } catch (err) { /* ignore */ }
        };

        let gpBindings = (() => {
            const stored = loadJSON(GP_BINDINGS_KEY, null);
            if (stored && stored.bindings && typeof stored.bindings === 'object') return { ...stored.bindings };
            return { ...GP_DEFAULT_BINDINGS };
        })();
        let gpSettings = { ...GP_DEFAULT_SETTINGS, ...loadJSON(GP_SETTINGS_KEY, {}) };
        gpSettings.deadzone = Math.min(0.9, Math.max(0.05, Number(gpSettings.deadzone) || 0.25));
        const persistBindings = () => saveJSON(GP_BINDINGS_KEY, { version: 1, bindings: gpBindings });
        const persistSettings = () => saveJSON(GP_SETTINGS_KEY, gpSettings);
        if (!loadJSON(GP_BINDINGS_KEY, null)) persistBindings();

        const isKnownToken = (t) => CORE_TOKENS.has(t) || customTokens.has(t);
        const allActions = () => [
            ...CORE_ACTIONS,
            ...customActions.map((a) => ({
                group: 'Custom Moves', token: a.token, label: a.name,
                hint: a.key ? `${a.key} · ${a.mode}` : a.mode,
            })),
        ];
        const actionLabel = (token) => {
            const a = allActions().find((x) => x.token === token);
            return a ? a.label : '';
        };
        const inputLabel = (id) => {
            const m = /^B(\d+)$/.exec(id);
            if (m) {
                const name = STD_BUTTON_NAMES[Number(m[1])];
                return name ? `${id} (${name})` : id;
            }
            return id;
        };
        const tileName = (id) => {
            const m = /^B(\d+)$/.exec(id);
            if (m) return STD_BUTTON_NAMES[Number(m[1])] || `Button ${m[1]}`;
            const a = /^A(\d+)([+-])$/.exec(id);
            if (a) return `Axis ${a[1]} ${a[2]}`;
            return id;
        };
        const escapeHtml = (s) => String(s).replace(/[&<>"']/g, (c) => (
            { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
        ));

        // ── Reading the controller ──
        let axisBaseline = {};
        const pickGamepad = () => {
            const pads = (navigator.getGamepads && navigator.getGamepads()) || [];
            let best = null;
            for (const p of pads) {
                if (p && p.connected && (!best || p.timestamp > best.timestamp)) best = p;
            }
            return best;
        };
        const axisIds = (i, standard) => {
            if (standard || i < 4) {
                if (i === 0) return ['LS-Left', 'LS-Right'];
                if (i === 1) return ['LS-Up', 'LS-Down'];
                if (i === 2) return ['RS-Left', 'RS-Right'];
                if (i === 3) return ['RS-Up', 'RS-Down'];
            }
            return [`A${i}-`, `A${i}+`];
        };
        const readInputs = (pad) => {
            const values = new Map();
            const active = new Set();
            const dz = gpSettings.deadzone;
            const buttonThreshold = Math.max(0.3, dz);
            pad.buttons.forEach((b, i) => {
                const isObj = b && typeof b === 'object';
                const v = isObj ? (Number(b.value) || 0) : (Number(b) || 0);
                const pressed = isObj ? !!b.pressed : v > 0.5;
                const val = Math.max(v, pressed ? 1 : 0);
                const id = `B${i}`;
                values.set(id, val);
                if (val >= buttonThreshold) active.add(id);
            });
            const standard = pad.mapping === 'standard';
            const baseKey = pad.index + ':' + pad.id;
            const base = axisBaseline[baseKey] || (axisBaseline[baseKey] = {});
            pad.axes.forEach((raw, i) => {
                let a = Number(raw) || 0;
                // Non-stick axes on some controllers rest at -1/+1 (e.g. triggers): measure from rest.
                if (i >= 4) {
                    if (base[i] === undefined) base[i] = a;
                    if (Math.abs(base[i]) > 0.5) a = (a - base[i]) / 2;
                }
                const [neg, pos] = axisIds(i, standard);
                const nv = Math.max(0, -a);
                const pv = Math.max(0, a);
                values.set(neg, nv);
                values.set(pos, pv);
                if (nv > dz) active.add(neg);
                if (pv > dz) active.add(pos);
            });
            return { values, active };
        };

        // ── Binder UI state ──
        let binderRoot = null;
        let tileEls = new Map();   // inputId -> tile element
        let rowEls = new Map();    // token -> row element
        let statusNameEl = null;
        let statusDotEl = null;
        let hintEl = null;
        let extraGroupEl = null;
        let armedToken = null;
        let selectedTile = null;
        let lastPadLabel = null;
        const suppressedInputs = new Set();  // inputs consumed by a bind capture until released

        const flash = (el) => {
            if (!el) return;
            el.classList.remove('fe-gp-flash');
            void el.offsetWidth;  // restart the CSS animation
            el.classList.add('fe-gp-flash');
            clearTimeout(el._gpFlashTimer);
            el._gpFlashTimer = setTimeout(() => el.classList.remove('fe-gp-flash'), 520);
        };
        const binderVisible = () => !!(binderRoot && binderRoot.isConnected && binderRoot.offsetParent !== null);
        const defaultHint = 'Click <b>Bind</b> on an action, then press a controller button or push a stick '
            + '(or click a tile). Or click a tile first, then <b>Bind</b>. <kbd>Esc</kbd> cancels.';
        const setHint = (html, armed) => {
            if (!hintEl) return;
            hintEl.innerHTML = html;
            hintEl.classList.toggle('fe-gp-hint--armed', !!armed);
        };

        const refreshBindingsUI = () => {
            if (!binderRoot) return;
            rowEls.forEach((row, token) => {
                const inputs = Object.keys(gpBindings).filter((id) => gpBindings[id] === token);
                const badges = row.querySelector('.fe-gp-badges');
                if (badges) {
                    badges.innerHTML = inputs.length
                        ? inputs.map((id) => `<span class="fe-gp-badge">${escapeHtml(inputLabel(id))}</span>`).join('')
                        : '<span class="fe-gp-badge fe-gp-badge--none">Unbound</span>';
                }
                row.classList.toggle('fe-gp-armed', token === armedToken);
            });
            tileEls.forEach((tile, id) => {
                const bindEl = tile.querySelector('.fe-gp-tile-bind');
                const token = gpBindings[id];
                const label = token && isKnownToken(token) ? actionLabel(token) : '';
                if (bindEl) bindEl.textContent = label || '—';
                tile.classList.toggle('fe-gp-bound', !!label);
                tile.classList.toggle('fe-gp-selected', id === selectedTile);
            });
        };

        const arm = (token) => {
            armedToken = token;
            selectedTile = null;
            setHint(`Press any gamepad button or stick for <b>${escapeHtml(actionLabel(token))}</b>… `
                + '(or click a tile · <kbd>Esc</kbd> to cancel)', true);
            refreshBindingsUI();
        };
        const disarm = () => {
            armedToken = null;
            setHint(defaultHint, false);
            refreshBindingsUI();
        };
        const assign = (inputId, token) => {
            gpBindings[inputId] = token;
            persistBindings();
            armedToken = null;
            selectedTile = null;
            setHint(`Bound <b>${escapeHtml(inputLabel(inputId))}</b> → <b>${escapeHtml(actionLabel(token))}</b>. `
                + defaultHint, false);
            refreshBindingsUI();
            flash(tileEls.get(inputId));
            flash(rowEls.get(token));
        };

        const makeTile = (id) => {
            const tile = document.createElement('div');
            tile.setAttribute('role', 'button');
            tile.tabIndex = 0;
            tile.className = 'fe-gp-tile';
            tile.dataset.gpInput = id;
            tile.innerHTML = `<span class="fe-gp-tile-name">${escapeHtml(tileName(id))}</span>`
                + `<span class="fe-gp-tile-id">${escapeHtml(id)}</span>`
                + '<span class="fe-gp-tile-bind">—</span><i class="fe-gp-meter"></i>';
            tileEls.set(id, tile);
            return tile;
        };
        const ensureExtraTile = (id) => {
            if (!binderRoot || tileEls.has(id) || STANDARD_TILE_IDS.has(id) || !extraGroupEl) return;
            extraGroupEl.hidden = false;
            extraGroupEl.querySelector('.fe-gp-tiles').appendChild(makeTile(id));
            refreshBindingsUI();
        };

        const buildRows = () => {
            if (!binderRoot) return;
            const wrap = binderRoot.querySelector('.fe-gp-actions');
            if (!wrap) return;
            if (armedToken && !isKnownToken(armedToken)) armedToken = null;
            rowEls = new Map();
            wrap.innerHTML = '';
            const groups = {};
            allActions().forEach((a) => { (groups[a.group] = groups[a.group] || []).push(a); });
            if (!groups['Custom Moves']) groups['Custom Moves'] = [];
            Object.keys(groups).forEach((g) => {
                const section = document.createElement('div');
                section.className = 'fe-gp-section';
                section.innerHTML = `<div class="fe-gp-section-title">${escapeHtml(g)}</div>`;
                if (!groups[g].length) {
                    section.insertAdjacentHTML('beforeend',
                        '<div class="fe-gp-empty">Save a move under <b>Custom Moves &amp; Actions</b> and it shows up here, ready to bind.</div>');
                }
                groups[g].forEach((a) => {
                    const row = document.createElement('div');
                    row.className = 'fe-gp-row';
                    row.dataset.gpToken = a.token;
                    row.innerHTML = `<span class="fe-gp-row-name">${escapeHtml(a.label)} <kbd>${escapeHtml(a.hint)}</kbd></span>`
                        + '<span class="fe-gp-badges"></span>'
                        + '<span role="button" tabindex="0" class="fe-gp-btn" data-gp-bind>Bind</span>'
                        + '<span role="button" tabindex="0" class="fe-gp-btn fe-gp-btn--ghost" data-gp-clear>Clear</span>';
                    rowEls.set(a.token, row);
                    section.appendChild(row);
                });
                wrap.appendChild(section);
            });
            if (!armedToken) setHint(defaultHint, false);
            refreshBindingsUI();
        };

        const buildBinder = (root) => {
            binderRoot = root;
            tileEls = new Map();
            root.dataset.built = '1';
            root.innerHTML = `
                <div class="fe-gp-status">
                    <span class="fe-gp-dot"></span>
                    <span class="fe-gp-name">Press any button on your controller to wake it</span>
                    <label class="fe-gp-setting">Deadzone
                        <input type="range" min="0.05" max="0.9" step="0.05" data-gp-deadzone>
                        <span class="fe-gp-deadzone-val"></span></label>
                    <label class="fe-gp-setting"><input type="checkbox" data-gp-enabled> Gamepad drives the game</label>
                    <span role="button" tabindex="0" class="fe-gp-btn fe-gp-btn--warn" data-gp-reset>Reset Defaults</span>
                </div>
                <div class="fe-gp-hint"></div>
                <div class="fe-gp-layout">
                    <div class="fe-gp-pad"></div>
                    <div class="fe-gp-actions"></div>
                </div>`;
            statusNameEl = root.querySelector('.fe-gp-name');
            statusDotEl = root.querySelector('.fe-gp-dot');
            hintEl = root.querySelector('.fe-gp-hint');
            const pad = root.querySelector('.fe-gp-pad');
            [...TILE_GROUPS, { title: 'Extra Inputs (non-standard controllers)', ids: [], extra: true }].forEach((g) => {
                const group = document.createElement('div');
                group.className = 'fe-gp-group';
                group.innerHTML = `<div class="fe-gp-section-title">${escapeHtml(g.title)}</div><div class="fe-gp-tiles"></div>`;
                const tiles = group.querySelector('.fe-gp-tiles');
                g.ids.forEach((id) => tiles.appendChild(makeTile(id)));
                if (g.extra) { group.hidden = true; extraGroupEl = group; }
                pad.appendChild(group);
            });
            // Re-add extra tiles learned earlier and any extra ids present in saved bindings
            Object.keys(gpBindings).forEach((id) => ensureExtraTile(id));

            const dz = root.querySelector('[data-gp-deadzone]');
            const dzVal = root.querySelector('.fe-gp-deadzone-val');
            const en = root.querySelector('[data-gp-enabled]');
            const syncSettingsUI = () => {
                dz.value = String(gpSettings.deadzone);
                dzVal.textContent = Number(gpSettings.deadzone).toFixed(2);
                en.checked = !!gpSettings.enabled;
            };
            syncSettingsUI();
            dz.addEventListener('input', () => {
                gpSettings.deadzone = Number(dz.value);
                dzVal.textContent = gpSettings.deadzone.toFixed(2);
                persistSettings();
            });
            en.addEventListener('change', () => {
                gpSettings.enabled = en.checked;
                persistSettings();
            });

            root.addEventListener('click', (e) => {
                const el = eventTargetEl(e);
                if (!el) return;
                if (el.closest('[data-gp-reset]')) {
                    gpBindings = { ...GP_DEFAULT_BINDINGS };
                    gpSettings = { ...GP_DEFAULT_SETTINGS };
                    persistBindings();
                    persistSettings();
                    syncSettingsUI();
                    armedToken = null;
                    selectedTile = null;
                    setHint('Defaults restored. ' + defaultHint, false);
                    refreshBindingsUI();
                    return;
                }
                const row = el.closest('.fe-gp-row');
                if (row && el.closest('[data-gp-bind]')) {
                    const token = row.dataset.gpToken;
                    if (selectedTile) assign(selectedTile, token);
                    else if (armedToken === token) disarm();
                    else arm(token);
                    return;
                }
                if (row && el.closest('[data-gp-clear]')) {
                    const token = row.dataset.gpToken;
                    Object.keys(gpBindings).forEach((id) => { if (gpBindings[id] === token) delete gpBindings[id]; });
                    persistBindings();
                    if (armedToken === token) armedToken = null;
                    refreshBindingsUI();
                    flash(row);
                    return;
                }
                const tile = el.closest('.fe-gp-tile');
                if (tile) {
                    const id = tile.dataset.gpInput;
                    flash(tile);
                    if (armedToken) {
                        assign(id, armedToken);
                    } else {
                        selectedTile = selectedTile === id ? null : id;
                        setHint(selectedTile
                            ? `Selected <b>${escapeHtml(inputLabel(id))}</b> — now click <b>Bind</b> on the action it should trigger (<kbd>Esc</kbd> cancels).`
                            : defaultHint, !!selectedTile);
                        refreshBindingsUI();
                        const bound = gpBindings[id];
                        if (bound) flash(rowEls.get(bound));
                    }
                }
            });
            lastPadLabel = null;
            buildRows();
            log('gamepad binder built');
        };

        const ensureBinder = () => {
            const root = document.getElementById('fe-gamepad-binder-root');
            if (root && root.dataset.built !== '1') buildBinder(root);
        };
        onCustomActionsChanged = () => buildRows();

        document.addEventListener('keydown', (e) => {
            if (e.key !== 'Escape' || (!armedToken && !selectedTile)) return;
            // Never swallow Escape used to leave fullscreen.
            const fsWrap = document.getElementById('iris-viewport-wrap');
            if (document.fullscreenElement || document.webkitFullscreenElement ||
                    (fsWrap && fsWrap.classList.contains('iris-fullscreen'))) {
                return;
            }
            e.preventDefault();
            selectedTile = null;
            disarm();
        }, true);

        const updateStatus = (pad) => {
            const label = pad
                ? `${pad.id} (${pad.mapping === 'standard' ? 'Standard' : 'Non-standard mapping'})`
                : 'Press any button on your controller to wake it';
            if (label === lastPadLabel || !statusNameEl) return;
            lastPadLabel = label;
            statusNameEl.textContent = label;
            if (statusDotEl) statusDotEl.classList.toggle('fe-gp-dot--on', !!pad);
        };
        window.addEventListener('gamepadconnected', (e) => {
            log(`gamepad connected: ${e.gamepad && e.gamepad.id}`);
            axisBaseline = {};
        });
        window.addEventListener('gamepaddisconnected', () => { axisBaseline = {}; });

        let prevActive = new Set();
        const sameSet = (a, b) => a.size === b.size && [...a].every((x) => b.has(x));

        const gamepadFrame = () => {
            requestAnimationFrame(gamepadFrame);
            const pad = pickGamepad();
            const visible = binderVisible();
            if (visible) updateStatus(pad);
            let values = new Map();
            let active = new Set();
            if (pad) ({ values, active } = readInputs(pad));

            const newly = [...active].filter((id) => !prevActive.has(id));
            suppressedInputs.forEach((id) => { if (!active.has(id)) suppressedInputs.delete(id); });

            // Bind capture: the next fresh press is assigned and not sent to the game.
            if (armedToken && newly.length) {
                const id = newly[0];
                ensureExtraTile(id);
                newly.forEach((n) => suppressedInputs.add(n));
                assign(id, armedToken);
            }

            // Live visualizer: every pressed tile glows, fresh presses flash (+ the bound action row).
            if (visible) {
                values.forEach((_, id) => { if (active.has(id)) ensureExtraTile(id); });
                const liveRows = new Set();
                tileEls.forEach((tile, id) => {
                    const on = active.has(id);
                    tile.classList.toggle('fe-gp-on', on);
                    tile.style.setProperty('--gp-val', String(Math.min(1, values.get(id) || 0)));
                    if (on && gpBindings[id]) liveRows.add(gpBindings[id]);
                });
                newly.forEach((id) => {
                    flash(tileEls.get(id));
                    const token = gpBindings[id];
                    if (token) flash(rowEls.get(token));
                });
                rowEls.forEach((row, token) => row.classList.toggle('fe-gp-live', liveRows.has(token)));
            }

            // Game emission (separate gamepadKeys set, merged with keyboard/mouse on send).
            const next = new Set();
            const fresh = [];
            if (gpSettings.enabled && !armedToken) {
                active.forEach((id) => {
                    if (suppressedInputs.has(id)) return;
                    const token = gpBindings[id];
                    if (!token || !isKnownToken(token)) return;
                    next.add(token);
                    if (!prevActive.has(id) && !gamepadKeys.has(token)) fresh.push(token);
                });
            }
            if (fresh.length || !sameSet(next, gamepadKeys)) {
                gamepadKeys.clear();
                next.forEach((t) => gamepadKeys.add(t));
                fresh.forEach((t) => { activatedKeys.add(t); pressTime[t] = Date.now(); });
                updateHUD();
                triggerSend();
            }
            prevActive = active;
        };

        setInterval(() => {
            syncCustomActions();
            ensureBinder();
        }, 400);
        syncCustomActions();
        ensureBinder();
        requestAnimationFrame(gamepadFrame);

        // When the browser blurs or is backgrounded, clear leftover HUD/key state
        window.addEventListener('blur', () => clearAllTrackedKeys('window_blur'));
        document.addEventListener('visibilitychange', () => {
            if (document.visibilityState !== 'visible') clearAllTrackedKeys('visibility_hidden');
        });

        console.log('[KeyHandler] keyboard, mouse, custom-move, and gamepad listeners attached');
    }

    setTimeout(tryInit, POLL);
})();

/** Debug panel: Ctrl+Alt+D toggles body.fe-debug-visible */
(function initDebugPanelToggle() {
    document.addEventListener(
        'keydown',
        (e) => {
            if (!e.ctrlKey || !e.altKey || e.metaKey) return;
            const k = e.key;
            if (k !== 'd' && k !== 'D') return;
            e.preventDefault();
            document.body.classList.toggle('fe-debug-visible');
        },
        true
    );
})();

/** Explore Parallel Worlds gallery: custom horizontal scroll progress bar
    The native scrollbar hides itself in Ubuntu overlay mode and cannot be forced visible with CSS.
    So JS builds a standalone scroll indicator and bypasses the native scrollbar API entirely. */
(function initGalleryScrollbar() {
    const GALLERY_SELECTOR = '.fe-ref-gallery-hscroll';
    const SCROLL_CONTAINER_SELECTOR = '.grid-wrap';
    const BAR_ID = 'fe-gallery-scrollbar';
    const POLL_INTERVAL = 500;
    const MAX_WAIT = 20000;
    let waited = 0;

    function createScrollbar(gallery, scrollContainer) {
        // Prevent creating the indicator twice
        if (document.getElementById(BAR_ID)) return;

        // Create the progress-bar container
        const bar = document.createElement('div');
        bar.id = BAR_ID;
        bar.className = 'fe-gallery-scrollbar';

        // Create the track
        const track = document.createElement('div');
        track.className = 'fe-gallery-sb-track';

        // Create the thumb
        const thumb = document.createElement('div');
        thumb.className = 'fe-gallery-sb-thumb';

        track.appendChild(thumb);
        bar.appendChild(track);

        // Append to the end of the gallery container
        gallery.appendChild(bar);

        // ── Update thumb position and width ──
        function updateThumb() {
            const { scrollLeft, scrollWidth, clientWidth } = scrollContainer;
            const scrollable = scrollWidth - clientWidth;
            if (scrollable <= 0) {
                bar.style.display = 'none';
                return;
            }
            bar.style.display = '';
            const ratio = scrollLeft / scrollable;
            const thumbWidthRatio = clientWidth / scrollWidth;
            const thumbWidth = Math.max(thumbWidthRatio * 100, 15); // minimum 15%
            const thumbLeft = ratio * (100 - thumbWidth);
            thumb.style.width = thumbWidth + '%';
            thumb.style.transform = `translateX(${thumbLeft / thumbWidth * 100}%)`;
        }

        // ── Listen for scroll events ──
        scrollContainer.addEventListener('scroll', updateThumb, { passive: true });

        // ── Watch for content changes (gallery images loading) ──
        const gridContainer = scrollContainer.querySelector('.grid-container');
        if (gridContainer) {
            const observer = new MutationObserver(() => {
                requestAnimationFrame(updateThumb);
            });
            observer.observe(gridContainer, { childList: true, subtree: true });
        }

        // ── Watch for container size changes (window resize, Gradio relayout) ──
        if (typeof ResizeObserver !== 'undefined') {
            const resizeObs = new ResizeObserver(() => requestAnimationFrame(updateThumb));
            resizeObs.observe(scrollContainer);
        }

        // ── Click the track to jump ──
        track.addEventListener('mousedown', (e) => {
            if (e.target === thumb) return; // dragging is handled by the thumb
            const rect = track.getBoundingClientRect();
            const clickRatio = (e.clientX - rect.left) / rect.width;
            const { scrollWidth, clientWidth } = scrollContainer;
            const scrollable = scrollWidth - clientWidth;
            scrollContainer.scrollTo({
                left: clickRatio * scrollable,
                behavior: 'smooth'
            });
        });

        // ── Drag the thumb ──
        let dragging = false;
        let dragStartX = 0;
        let dragStartScrollLeft = 0;

        thumb.addEventListener('mousedown', (e) => {
            e.preventDefault();
            e.stopPropagation();
            dragging = true;
            dragStartX = e.clientX;
            dragStartScrollLeft = scrollContainer.scrollLeft;
            document.body.style.cursor = 'grabbing';
            document.body.style.userSelect = 'none';
        });

        document.addEventListener('mousemove', (e) => {
            if (!dragging) return;
            const dx = e.clientX - dragStartX;
            const { scrollWidth, clientWidth } = scrollContainer;
            const trackWidth = track.getBoundingClientRect().width;
            // Map drag distance to scroll distance
            const scrollRatio = dx / trackWidth;
            const scrollable = scrollWidth - clientWidth;
            scrollContainer.scrollLeft = dragStartScrollLeft + scrollRatio * scrollable;
        });

        document.addEventListener('mouseup', () => {
            if (!dragging) return;
            dragging = false;
            document.body.style.cursor = '';
            document.body.style.userSelect = '';
        });

        // Initial update
        updateThumb();
        // Update again after a delay (wait for image-load layout changes)
        setTimeout(updateThumb, 1000);
        setTimeout(updateThumb, 3000);

        console.log('[GalleryScrollbar] custom scrollbar created');
    }

    function tryInit() {
        const gallery = document.querySelector(GALLERY_SELECTOR);
        if (!gallery) {
            waited += POLL_INTERVAL;
            if (waited < MAX_WAIT) {
                setTimeout(tryInit, POLL_INTERVAL);
            } else {
                console.warn('[GalleryScrollbar] gallery element not found after waiting');
            }
            return;
        }
        const scrollContainer = gallery.querySelector(SCROLL_CONTAINER_SELECTOR);
        if (!scrollContainer) {
            waited += POLL_INTERVAL;
            if (waited < MAX_WAIT) {
                setTimeout(tryInit, POLL_INTERVAL);
            } else {
                console.warn('[GalleryScrollbar] .grid-wrap not found after waiting');
            }
            return;
        }
        // Check whether the content is scrollable
        const scrollable = scrollContainer.scrollWidth - scrollContainer.clientWidth;
        if (scrollable <= 0) {
            // Content does not overflow yet; it may still be loading, so keep waiting
            waited += POLL_INTERVAL;
            if (waited < MAX_WAIT) {
                setTimeout(tryInit, POLL_INTERVAL);
            }
            return;
        }
        createScrollbar(gallery, scrollContainer);
    }

    // Initialize after the DOM is ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', () => setTimeout(tryInit, POLL_INTERVAL));
    } else {
        setTimeout(tryInit, POLL_INTERVAL);
    }
})();


/** Character action / Global world: after Enter submits the box, blur so WASD / IJKL can resume. */
(function initLivePromptInputs() {
    document.addEventListener('keydown', (e) => {
        if (e.key !== 'Enter' || e.shiftKey || e.repeat) return;
        const el = e.target;
        if (!el || !el.closest) return;
        if (!el.closest('#live-event-input, #live-world-input')) return;
        // Do not preventDefault - Gradio's .submit() needs the Enter key.
        const node = el;
        setTimeout(() => {
            try { node.blur(); } catch (err) { /* ignore */ }
        }, 0);
    });
})();

/** Viewport fullscreen toggle (native Fullscreen API + .iris-fullscreen fallback).
    Esc exits: the Fullscreen API handles this natively, and we also handle the
    fallback class here. Escape is never preventDefault'd by this helper. */
(function initViewportFullscreen() {
    const WRAP_ID = 'iris-viewport-wrap';
    const BTN_ID = 'iris-fullscreen-btn';
    const FALLBACK_CLASS = 'iris-fullscreen';

    const wrap = () => document.getElementById(WRAP_ID);
    const btn = () => document.getElementById(BTN_ID);
    const fsElement = () => document.fullscreenElement || document.webkitFullscreenElement || null;
    const isFallback = () => {
        const el = wrap();
        return !!(el && el.classList.contains(FALLBACK_CLASS));
    };
    const isActive = () => {
        const el = wrap();
        if (!el) return false;
        const current = fsElement();
        return current === el || el.contains(current) || isFallback();
    };

    const syncButton = () => {
        const button = btn();
        if (!button) return;
        const on = isActive();
        button.classList.toggle('is-fullscreen', on);
        button.setAttribute('aria-pressed', on ? 'true' : 'false');
        const label = 'Fullscreen / Exit fullscreen (Esc)';
        button.setAttribute('title', label);
        button.setAttribute('aria-label', label);
    };

    const requestNative = (el) => {
        if (!el) return Promise.reject(new Error('no wrap'));
        if (el.requestFullscreen) return el.requestFullscreen();
        if (el.webkitRequestFullscreen) return Promise.resolve(el.webkitRequestFullscreen());
        return Promise.reject(new Error('no fullscreen api'));
    };
    const exitNative = () => {
        if (document.exitFullscreen) return document.exitFullscreen();
        if (document.webkitExitFullscreen) return Promise.resolve(document.webkitExitFullscreen());
        return Promise.resolve();
    };

    const enterFallback = () => {
        const el = wrap();
        if (!el) return;
        el.classList.add(FALLBACK_CLASS);
        document.body.classList.add('iris-fallback-fullscreen');
        syncButton();
    };
    const exitFallback = () => {
        const el = wrap();
        if (el) el.classList.remove(FALLBACK_CLASS);
        document.body.classList.remove('iris-fallback-fullscreen');
        syncButton();
    };

    const toggle = () => {
        const el = wrap();
        if (!el) return;
        if (isActive()) {
            if (fsElement()) {
                Promise.resolve(exitNative()).catch(() => {}).finally(exitFallback);
            } else {
                exitFallback();
            }
            return;
        }
        Promise.resolve(requestNative(el)).then(syncButton).catch(() => {
            enterFallback();
        });
    };

    document.addEventListener('click', (e) => {
        const target = e.target && e.target.closest ? e.target.closest('#' + BTN_ID) : null;
        if (!target) return;
        e.preventDefault();
        e.stopPropagation();
        toggle();
    });

    document.addEventListener('fullscreenchange', syncButton);
    document.addEventListener('webkitfullscreenchange', syncButton);

    // Fallback only: native fullscreen already exits on Escape. Never swallow the key.
    document.addEventListener('keydown', (e) => {
        if (e.key !== 'Escape') return;
        if (isFallback()) exitFallback();
    }, true);

    const ready = () => syncButton();
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', ready);
    } else {
        ready();
    }
    setTimeout(syncButton, 500);
})();


/** Live loading bar (between the title and the video) + Stop / Kill side strip.
 *  Polls GET /iris/loading-status: every 0.4 s while Iris loads, every 2 s afterwards.
 *  This plain JSON route lives outside Gradio's queue, so it keeps updating even while
 *  the model is loading or a world is streaming. */
(function initIrisLoadingPanel() {
    const STATUS_URL = '/iris/loading-status';
    const KILL_URL = '/iris/kill';
    const PANEL_ID = 'iris-loading-panel';
    const STATES = ['is-loading', 'is-ready', 'is-stopped', 'is-killing', 'is-error', 'is-offline', 'is-idle'];
    let timer = null;
    let failures = 0;
    let killRequested = false;
    let lastStatus = null;

    const $ = (id) => document.getElementById(id);
    const setText = (id, text) => { const el = $(id); if (el && el.textContent !== text) el.textContent = text; };

    function setState(panel, name) {
        STATES.forEach((c) => panel.classList.toggle(c, c === 'is-' + name));
        panel.setAttribute('data-status', name);
    }

    function setSteps(panel, activeIdx, status) {
        panel.querySelectorAll('.iris-load-step').forEach((li, i) => {
            const n = i + 1;
            li.classList.toggle('is-done', status === 'ready' || n < activeIdx);
            li.classList.toggle('is-active', status === 'loading' && n === activeIdx);
            li.classList.toggle('is-failed', status === 'error' && n === activeIdx);
        });
    }

    function setButtons(disabled) {
        ['iris-stop-btn', 'iris-kill-btn'].forEach((id) => {
            const root = $(id);
            const btn = root && (root.tagName === 'BUTTON' ? root : root.querySelector('button'));
            if (btn) btn.disabled = !!disabled;
        });
    }

    function render(d) {
        const panel = $(PANEL_ID);
        if (!panel) return;
        const status = d.status || 'loading';
        setState(panel, status);
        const pct = Math.max(0, Math.min(100, Number(d.percent) || 0));
        const fill = $('iris-load-fill');
        if (fill) fill.style.width = pct.toFixed(1) + '%';
        setText('iris-load-pct', Math.floor(pct) + '%');
        if (status === 'ready') {
            const secs = d.load_seconds != null ? ' (' + Math.round(d.load_seconds) + 's)' : '';
            setText('iris-load-title', (d.stage_title || 'Ready — Iris is loaded') + secs
                + (d.generating ? ' · your world is live' : ''));
            panel.title = d.detail || '';
        } else {
            setText('iris-load-title', d.stage_title || '');
            panel.title = '';
        }
        setText('iris-load-stage', status === 'loading' || status === 'error'
            ? 'Step ' + d.stage_index + ' of ' + d.total_stages : '');
        setText('iris-load-detail', d.detail || '');
        const sub = [d.sub_text, d.note].filter(Boolean).join(' · ');
        setText('iris-load-sub', sub);
        setText('iris-load-elapsed', status === 'loading'
            ? 'Time so far: ' + (Number(d.elapsed_sec) || 0).toFixed(1) + 's'
            : (status === 'error' ? 'Stopped after ' + (Number(d.elapsed_sec) || 0).toFixed(1) + 's' : ''));
        setText('iris-load-mem', d.memory_text || '');
        setSteps(panel, Number(d.stage_index) || 0, status);
        if (status === 'killing') setButtons(true);
        lastStatus = status;
    }

    function renderOffline() {
        const panel = $(PANEL_ID);
        if (!panel) return;
        setState(panel, 'offline');
        if (killRequested) {
            setText('iris-load-title', 'Iris is shut down');
            setText('iris-load-detail', 'Iris has been shut down and everything it was using on your graphics card '
                + 'and in memory (RAM) is free again. Run PLAY.bat when you want to start again.');
        } else {
            setText('iris-load-title', "Can't reach Iris right now");
            setText('iris-load-detail', 'The page lost contact with the Iris server. If you closed it, clicked Kill or ran '
                + 'STOP.bat, run PLAY.bat to start it again. Otherwise it may just be very busy; this message clears '
                + 'by itself when it answers again.');
        }
        ['iris-load-sub', 'iris-load-elapsed', 'iris-load-mem'].forEach((id) => setText(id, ''));
        setButtons(true);
        lastStatus = 'offline';
    }

    function schedule(ms) {
        clearTimeout(timer);
        timer = setTimeout(poll, ms);
    }

    async function poll() {
        let next = 2000;
        try {
            const r = await fetch(STATUS_URL, { cache: 'no-store' });
            if (!r.ok) throw new Error('HTTP ' + r.status);
            const d = await r.json();
            failures = 0;
            if (lastStatus === 'offline' && !killRequested) setButtons(false);
            render(d);
            next = Number(d.poll_ms) || 2000;
        } catch (e) {
            failures += 1;
            if (killRequested || failures >= 3) renderOffline();
            next = killRequested ? 5000 : (failures < 3 ? 600 : 3000);
        }
        schedule(next);
    }

    window.irisKill = async function irisKill() {
        if (killRequested) return;
        const ok = window.confirm('Kill Iris?\n\nThis shuts the Iris server down completely and frees all '
            + 'graphics-card memory (VRAM) and RAM right away. The page stops working until you run PLAY.bat again.');
        if (!ok) return;
        killRequested = true;
        render({
            status: 'killing', percent: 100, stage_index: 0, total_stages: 0,
            stage_title: 'Shutting down Iris',
            detail: 'Shutting down Iris and freeing GPU/RAM... Run PLAY.bat when you want to start again.',
        });
        try {
            const r = await fetch(KILL_URL, { method: 'POST', cache: 'no-store' });
            if (r.ok) render(await r.json());
        } catch (e) { /* the server may already be gone - that is the point */ }
        schedule(1500);
    };

    // Ask for a fresh status right after Stop so the panel switches without waiting.
    document.addEventListener('click', (e) => {
        const t = e.target && e.target.closest ? e.target.closest('#iris-stop-btn') : null;
        if (t) { schedule(350); setTimeout(poll, 1500); }
    }, true);

    let waited = 0;
    (function waitForPanel() {
        if ($(PANEL_ID)) { poll(); return; }
        waited += 200;
        if (waited < 20000) setTimeout(waitForPanel, 200);
    })();
})();
