import { renderUniformsViews } from './common.js?v=20261222a'

const MAX_PITCH = 1.53; // ~87.7 deg (shared by Orbit and Free Fly for zero-snap transitions)
const DEFAULT_FLY_SPEED = 140.0;
const MIN_FLY_SPEED = 10.0;
const MAX_FLY_SPEED = 400.0;
const FLY_BOOST_MULT = 3.0;
const KEY_MAP = new Map([
    ['ArrowUp', 'forward'],
    ['ArrowDown', 'backward'],
    ['ArrowLeft', 'left'],
    ['ArrowRight', 'right'],
    ['Space', 'up'],
    ['PageUp', 'up'],
    ['KeyC', 'down'],
    ['PageDown', 'down'],
    ['ShiftLeft', 'fast'],
    ['ShiftRight', 'fast'],
]);
const NAV_KEYS = new Set(['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'PageUp', 'PageDown']);

export class Camera {
    constructor(canvasElement) {
        this.canvasElement = canvasElement;
        this.mode = 'orbit';
        this.isLocked = false;
        this.onPointerDown = null;
        this.onStateChange = null;
        this.onLockError = null;
        this.onLockedClick = null;
        this.onActivity = null;

        this.isDragging = false;
        this.isPanning = false;
        this.prevX = 0;
        this.prevY = 0;

        this.currentXtheta = 0;
        this.currentYtheta = -0.5;
        this.orbitSensitivity = 0.0055;
        this.currentDistance = 300;
        this.minDistance = 28;
        this.maxDistance = 900;
        this.flyRange = this.maxDistance + 250;
        this.target = [0, 0, 0];

        // Right-handed FPS Free-Fly state (yaw=0, pitch=0 faces -Z)
        this.yaw = 0;
        this.pitch = 0;
        this.mouseSensitivity = 0.0024;
        this.position = [0, 0, 0];
        this.velocity = [0, 0, 0];
        this.flyBaseSpeed = DEFAULT_FLY_SPEED;
        this.orbitMoveSpeed = 120.0;
        this.orbitFastSpeed = 280.0;
        this.dirty = true;

        this._ignoreMoveEvents = 0;
        this._lockTimeMs = 0;
        this._lastErrorMs = 0;
        this._rawMouseUnsupported = false;
        this._touchN = 0;
        this._touchX = 0;
        this._touchY = 0;
        this._touchD = 0;
        this._grabbed = false;
        this._touchEv = { button: 0, clientX: 0, clientY: 0 };

        this._view = renderUniformsViews.view_matrix;
        this._invView = renderUniformsViews.inv_view_matrix;
        this._proj = renderUniformsViews.projection_matrix;
        this._invProj = renderUniformsViews.inv_projection_matrix;

        this.keys = {
            forward: false,
            backward: false,
            left: false,
            right: false,
            up: false,
            down: false,
            fast: false,
        };

        canvasElement.style.touchAction = 'none';

        canvasElement.addEventListener('mousedown', (event) => {
            this.focusCanvas();
            if (this.mode === 'fly') {
                event.preventDefault();
                if (this.isLocked) {
                    if (event.button === 0 && this.onLockedClick) {
                        this.onLockedClick();
                    }
                    return;
                }
                if (event.button === 0) {
                    this.prevX = event.clientX;
                    this.prevY = event.clientY;
                    this.isDragging = true; // fallback drag-look if pointer lock is blocked
                    this.requestFlyLock();
                }
                return;
            }

            if (event.button === 0 && !event.shiftKey && this.onPointerDown && this.onPointerDown(event) === true) {
                event.preventDefault();
                return;
            }
            event.preventDefault();
            this.prevX = event.clientX;
            this.prevY = event.clientY;

            // Right-click, middle-click, or Shift+Left-click pans the camera freely in orbit mode
            this.isPanning = event.button === 2 || event.button === 1 || event.shiftKey;
            this.isDragging = !this.isPanning;
        });

        canvasElement.addEventListener('wheel', (event) => {
            event.preventDefault();
            const rawDy = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaMode === 2 ? event.deltaY * 120 : event.deltaY;
            if (!rawDy) return;
            const dy = Math.max(-120, Math.min(120, rawDy));

            if (this.mode === 'fly') {
                this.setFlySpeed(this.flyBaseSpeed * Math.exp(-dy * 0.0013));
            } else {
                const next = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance * Math.exp(dy * 0.0013)));
                if (next === this.currentDistance) return;
                this.currentDistance = next;
                this.recalculateView();
            }
        }, { passive: false });

        const look = (dx, dy) => {
            if (this.mode === 'fly') {
                this.yaw -= dx * this.mouseSensitivity;
                this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch - dy * this.mouseSensitivity));
            } else {
                this.currentXtheta -= this.orbitSensitivity * dx;
                this.currentYtheta = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.currentYtheta - this.orbitSensitivity * dy));
            }
            this.recalculateView();
        };

        window.addEventListener('mousemove', (event) => {
            if (this.mode === 'fly') {
                let dx, dy;
                if (this.isLocked) {
                    if (this._ignoreMoveEvents > 0) {
                        this._ignoreMoveEvents--;
                        return;
                    }
                    dx = event.movementX || 0;
                    dy = event.movementY || 0;
                    if (dx === 0 && dy === 0) return;
                    if ((Math.abs(dx) > 250 || Math.abs(dy) > 250) && performance.now() - this._lockTimeMs < 120) {
                        return;
                    }
                    dx = Math.max(-200, Math.min(200, dx));
                    dy = Math.max(-200, Math.min(200, dy));
                } else if (this.isDragging) {
                    dx = event.clientX - this.prevX;
                    dy = event.clientY - this.prevY;
                    this.prevX = event.clientX;
                    this.prevY = event.clientY;
                    if (dx === 0 && dy === 0) return;
                } else {
                    return;
                }
                look(dx, dy);
                return;
            }

            if (this.isPanning || this.isDragging) {
                const dx = event.clientX - this.prevX;
                const dy = event.clientY - this.prevY;
                this.prevX = event.clientX;
                this.prevY = event.clientY;
                if (dx === 0 && dy === 0) return;
                if (this.isPanning) {
                    this.panByPixels(dx, dy);
                } else {
                    look(dx, dy);
                }
            }
        });

        window.addEventListener('mouseup', () => {
            this.isDragging = false;
            this.isPanning = false;
        });

        const setTouch = (t) => {
            if (t.length === 1) {
                this._touchN = 1;
                this._touchX = t[0].clientX;
                this._touchY = t[0].clientY;
                this._touchD = 0;
            } else {
                const t0 = t[0], t1 = t[1];
                this._touchN = 2;
                this._touchX = (t0.clientX + t1.clientX) * 0.5;
                this._touchY = (t0.clientY + t1.clientY) * 0.5;
                this._touchD = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
            }
        };
        canvasElement.addEventListener('touchstart', (event) => {
            const t = event.targetTouches;
            if (!t.length) return;
            event.preventDefault();
            this.focusCanvas();
            if (t.length === 1) {
                if (this.mode === 'orbit' && this.onPointerDown) {
                    this._touchEv.button = 0;
                    this._touchEv.clientX = t[0].clientX;
                    this._touchEv.clientY = t[0].clientY;
                    this._grabbed = this.onPointerDown(this._touchEv) === true;
                } else {
                    this._grabbed = false;
                }
            }
            if (this._grabbed) {
                this._touchN = 0;
            } else {
                setTouch(t);
            }
        }, { passive: false });
        canvasElement.addEventListener('touchmove', (event) => {
            const t = event.targetTouches;
            if (!this._touchN || !t.length) return;
            event.preventDefault();
            let n, x, y, d;
            if (t.length === 1) {
                n = 1;
                x = t[0].clientX;
                y = t[0].clientY;
                d = 0;
            } else {
                const t0 = t[0], t1 = t[1];
                n = 2;
                x = (t0.clientX + t1.clientX) * 0.5;
                y = (t0.clientY + t1.clientY) * 0.5;
                d = Math.hypot(t1.clientX - t0.clientX, t1.clientY - t0.clientY);
            }
            if (n !== this._touchN) {
                this._touchN = n;
                this._touchX = x;
                this._touchY = y;
                this._touchD = d;
                return;
            }
            const dx = x - this._touchX;
            const dy = y - this._touchY;
            const prevD = this._touchD;
            this._touchX = x;
            this._touchY = y;
            this._touchD = d;
            if (n === 1) {
                if (dx !== 0 || dy !== 0) look(dx, dy);
            } else if (this.mode !== 'fly') {
                let zoomed = false;
                if (prevD > 1 && d > 1) {
                    const nextDist = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance * prevD / d));
                    if (nextDist !== this.currentDistance) {
                        this.currentDistance = nextDist;
                        zoomed = true;
                    }
                }
                if (dx !== 0 || dy !== 0) {
                    this.panByPixels(dx, dy);
                } else if (zoomed) {
                    this.recalculateView();
                }
            }
        }, { passive: false });
        const endTouch = (event) => {
            const t = event.targetTouches;
            if (!t.length) {
                this._touchN = 0;
                this._grabbed = false;
            } else if (!this._grabbed) {
                setTouch(t);
            } else {
                this._touchN = 0;
            }
        };
        canvasElement.addEventListener('touchend', endTouch);
        canvasElement.addEventListener('touchcancel', endTouch);

        document.addEventListener('pointerlockchange', () => {
            const locked = document.pointerLockElement === canvasElement;
            if (locked && this.mode !== 'fly') { this.exitFlyLock(); return; }
            if (locked === this.isLocked) return;
            this.isLocked = locked;
            this.isDragging = false;
            this.isPanning = false;
            this._touchN = 0;
            this._grabbed = false;
            if (locked) {
                this.focusCanvas();
                this._ignoreMoveEvents = 2;
                this._lockTimeMs = performance.now();
            } else {
                this.clearKeys();
            }
            this._notifyState();
        });

        document.addEventListener('pointerlockerror', () => {
            this._emitLockError();
        });

        canvasElement.addEventListener('contextmenu', (event) => {
            event.preventDefault();
        });

        const onControl = (event) => !this.isLocked && event.target?.closest?.('#bar, button, input, a, summary');
        document.addEventListener('keydown', (event) => {
            if (event.metaKey) {
                const prevFast = this.keys.fast;
                this.clearKeys();
                if (this.mode === 'fly' && prevFast) this._notifyState();
                return;
            }
            if (event.ctrlKey || event.altKey) return;
            const tgt = event.target;
            const isTextInput = tgt && tgt.tagName === 'INPUT' && tgt.type !== 'checkbox' && tgt.type !== 'button' && tgt.type !== 'range';
            const isSelect = tgt && tgt.tagName === 'SELECT';

            if (isTextInput || isSelect) {
                if (!this.isLocked) return;
                this.focusCanvas();
            }

            if (onControl(event)) return;
            if (NAV_KEYS.has(event.code)) {
                event.preventDefault();
                if (this.isLocked || this.mode === 'fly') {
                    event.stopPropagation();
                }
            }
            this._setKey(event.code, true);
        }, true);

        document.addEventListener('keyup', (event) => {
            if ((this.isLocked || this.mode === 'fly') && event.code === 'Space' && !onControl(event)) {
                event.preventDefault();
                event.stopPropagation();
            }
            this._setKey(event.code, false);
        }, true);

        const handleFocusLoss = () => {
            this.isDragging = false;
            this.isPanning = false;
            this._touchN = 0;
            this._grabbed = false;
            this.clearKeys();
            this.velocity.fill(0);
            if (this.mode === 'fly') this._notifyState();
        };

        window.addEventListener('blur', handleFocusLoss);
        document.addEventListener('visibilitychange', () => {
            if (document.hidden) handleFocusLoss();
        });
    }

    _notifyState() {
        if (this.onStateChange) this.onStateChange(this);
    }

    _emitLockError() {
        const now = performance.now();
        if (now - this._lastErrorMs < 300) return;
        this._lastErrorMs = now;
        if (this.onLockError) this.onLockError();
    }

    _setKey(code, pressed) {
        const key = KEY_MAP.get(code);
        if (!key) return;
        const prev = this.keys[key];
        this.keys[key] = pressed;
        if (key === 'fast') {
            if (this.mode === 'fly' && pressed !== prev) {
                this._notifyState();
            }
            return;
        }
        if (this.onActivity) {
            const k = this.keys;
            if ((pressed && !prev) || (!pressed && prev && (k.forward !== k.backward || k.right !== k.left || k.up !== k.down))) {
                this.onActivity();
            }
        }
    }

    clearKeys() {
        for (const k in this.keys) this.keys[k] = false;
    }

    getEffectiveFlySpeed() {
        return this.flyBaseSpeed * (this.keys.fast ? FLY_BOOST_MULT : 1.0);
    }

    setFlySpeed(val) {
        const clamped = Math.max(MIN_FLY_SPEED, Math.min(MAX_FLY_SPEED, Number(val) || DEFAULT_FLY_SPEED));
        if (Math.abs(clamped - this.flyBaseSpeed) < 1e-4) return;
        this.flyBaseSpeed = clamped;
        this._notifyState();
    }

    focusCanvas() {
        const el = this.canvasElement;
        const active = document.activeElement;
        if (active === el) return;
        if (active && active !== document.body && active !== document.documentElement && typeof active.blur === 'function') {
            active.blur();
        }
        if (el && typeof el.focus === 'function') {
            el.focus({ preventScroll: true });
        }
    }

    async requestFlyLock() {
        if (this.mode !== 'fly' || this.isLocked) return;
        this.focusCanvas();
        const el = this.canvasElement;
        if (!el || !el.requestPointerLock) {
            this._emitLockError();
            return;
        }
        try {
            const p = this._rawMouseUnsupported
                ? el.requestPointerLock()
                : el.requestPointerLock({ unadjustedMovement: true });
            if (p && typeof p.then === 'function') await p;
        } catch (err) {
            if (this.mode !== 'fly' || this.isLocked) return;
            if (!this._rawMouseUnsupported && (err?.name === 'NotSupportedError' || err?.name === 'TypeError')) {
                this._rawMouseUnsupported = true;
                try {
                    const p2 = el.requestPointerLock();
                    if (p2 && typeof p2.then === 'function') await p2;
                } catch {
                    if (this.mode === 'fly' && !this.isLocked) this._emitLockError();
                }
                return;
            }
            this._emitLockError();
        }
    }

    exitFlyLock() {
        if (document.pointerLockElement === this.canvasElement && document.exitPointerLock) {
            document.exitPointerLock();
        }
    }

    syncFlyFromOrbit() {
        const prev = this.mode;
        this.mode = 'orbit';
        this.recalculateView();
        this.mode = prev;
        this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.currentYtheta));
        this.yaw = this.currentXtheta;
    }

    syncOrbitFromFly() {
        const dist = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance));
        const pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch));
        const cp = Math.cos(pitch);
        this.target[0] = this.position[0] - Math.sin(this.yaw) * cp * dist;
        this.target[1] = this.position[1] + Math.sin(pitch) * dist;
        this.target[2] = this.position[2] - Math.cos(this.yaw) * cp * dist;
        this.currentDistance = dist;
        this.currentXtheta = this.yaw;
        this.currentYtheta = pitch;
    }

    setMode(mode, { lock = true } = {}) {
        const next = mode === 'fly' ? 'fly' : 'orbit';
        if (next === this.mode) {
            if (next === 'fly' && lock && !this.isLocked) this.requestFlyLock();
            return;
        }
        if (next === 'fly') {
            this.syncFlyFromOrbit();
        } else {
            this.syncOrbitFromFly();
        }
        this.mode = next;
        this.velocity.fill(0);
        this.clearKeys();
        this.isDragging = false;
        this.isPanning = false;
        this._touchN = 0;
        this._grabbed = false;

        if (next === 'orbit') {
            this.exitFlyLock();
        } else if (lock) {
            this.requestFlyLock();
        }
        this.recalculateView();
        this._notifyState();
    }

    setProjection(canvasElement, fov, aspect) {
        const a = Math.max(
            0.1,
            aspect > 0 && Number.isFinite(aspect)
                ? aspect
                : canvasElement.clientWidth / Math.max(1, canvasElement.clientHeight)
        );
        const near = 0.5;
        const fy = 1.0 / Math.tan(fov * 0.5);
        const fx = fy / a;
        const p = this._proj;
        if (p[0] === Math.fround(fx) && p[5] === Math.fround(fy) && p[11] === -1.0 && p[14] === near) return;
        p.fill(0);
        p[0] = fx; p[5] = fy; p[11] = -1.0; p[14] = near;
        const ip = this._invProj;
        ip.fill(0);
        ip[0] = 1.0 / fx; ip[5] = 1.0 / fy; ip[11] = 1.0 / near; ip[14] = -1.0;
        this.dirty = true;
        if (this.onActivity) this.onActivity();
    }

    panByPixels(dx, dy) {
        const panScale = this.currentDistance * 0.0014;
        const rx = this._invView[0], ry = this._invView[1], rz = this._invView[2];
        const ux = this._invView[4], uy = this._invView[5], uz = this._invView[6];
        this.target[0] += (-dx * rx + dy * ux) * panScale;
        this.target[1] += (-dx * ry + dy * uy) * panScale;
        this.target[2] += (-dx * rz + dy * uz) * panScale;
        this.recalculateView();
    }

    reset(canvasElement, initDistance, target, fov, xTheta = 0.56 + Math.PI, yTheta = -0.52, aspect) {
        this.target = [target[0], target[1], target[2]];
        this.currentXtheta = xTheta;
        this.currentYtheta = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, yTheta));
        this.maxDistance = Math.max(900, initDistance);
        this.flyRange = this.maxDistance + 250;
        this.currentDistance = Math.max(this.minDistance, Math.min(this.maxDistance, initDistance));
        this.velocity.fill(0);
        this.clearKeys();
        this.isDragging = false;
        this.isPanning = false;
        this._touchN = 0;
        this._grabbed = false;

        this.setProjection(canvasElement, fov, aspect);
        this.syncFlyFromOrbit();
        this._notifyState();
    }

    isMoving() {
        const k = this.keys;
        if (k.forward !== k.backward || k.right !== k.left || k.up !== k.down) return true;
        if (this.mode !== 'fly') return false;
        const v = this.velocity;
        return v[0] !== 0 || v[1] !== 0 || v[2] !== 0;
    }

    update(deltaTime) {
        const dtC = deltaTime > 0 ? Math.min(deltaTime, 0.05) : 0;
        const iF = (this.keys.forward ? 1 : 0) - (this.keys.backward ? 1 : 0);
        const iR = (this.keys.right ? 1 : 0) - (this.keys.left ? 1 : 0);
        const iU = (this.keys.up ? 1 : 0) - (this.keys.down ? 1 : 0);
        const hasInput = iF !== 0 || iR !== 0 || iU !== 0;

        if (this.mode === 'fly') {
            const vel = this.velocity;
            if (!hasInput && vel[0] === 0 && vel[1] === 0 && vel[2] === 0) return;

            let wx = -this._invView[8] * iF + this._invView[0] * iR;
            let wy = -this._invView[9] * iF + iU;
            let wz = -this._invView[10] * iF + this._invView[2] * iR;
            const wLen = Math.hypot(wx, wy, wz);
            if (wLen > 1) {
                wx /= wLen; wy /= wLen; wz /= wLen;
            }

            const effSpeed = this.getEffectiveFlySpeed();
            const tx = wx * effSpeed;
            const ty = wy * effSpeed;
            const tz = wz * effSpeed;

            const tau = hasInput ? 0.12 : 0.22;
            const a = 1.0 - Math.exp(-dtC / tau);
            this.velocity[0] += (tx - this.velocity[0]) * a;
            this.velocity[1] += (ty - this.velocity[1]) * a;
            this.velocity[2] += (tz - this.velocity[2]) * a;

            if (!hasInput && Math.hypot(this.velocity[0], this.velocity[1], this.velocity[2]) < 0.08) {
                this.velocity.fill(0);
                return;
            }

            for (let i = 0; i < 3; i++) {
                const moved = this.position[i] + this.velocity[i] * dtC;
                this.position[i] = Math.max(this.target[i] - this.flyRange, Math.min(this.target[i] + this.flyRange, moved));
            }
            this.recalculateView();
            return;
        }

        if (!hasInput) return;

        const speed = (this.keys.fast ? this.orbitFastSpeed : this.orbitMoveSpeed) * dtC;
        const rx = this._invView[0], rz = this._invView[2];
        let wx = rz * iF + rx * iR;
        let wy = iU;
        let wz = -rx * iF + rz * iR;
        const wLen = Math.hypot(wx, wy, wz);
        if (wLen > 1) {
            wx /= wLen; wy /= wLen; wz /= wLen;
        }

        this.target[0] += wx * speed;
        this.target[1] += wy * speed;
        this.target[2] += wz * speed;
        this.recalculateView();
    }

    recalculateView() {
        const p = this.position;
        const fly = this.mode === 'fly';
        const yaw = fly ? this.yaw : this.currentXtheta;
        const pitch = fly ? this.pitch : this.currentYtheta;
        const cp = Math.cos(pitch), sp = Math.sin(pitch);
        const cy = Math.cos(yaw), sy = Math.sin(yaw);
        const bx = sy * cp, by = -sp, bz = cy * cp;
        if (!fly) {
            p[0] = this.target[0] + bx * this.currentDistance;
            p[1] = this.target[1] + by * this.currentDistance;
            p[2] = this.target[2] + bz * this.currentDistance;
        }

        const rx = cy, rz = -sy;
        const ux = sy * sp, uy = cp, uz = cy * sp;
        const px = p[0], py = p[1], pz = p[2];
        const iv = this._invView;
        if (
            iv[0] === Math.fround(rx) && iv[1] === 0 && iv[2] === Math.fround(rz) && iv[3] === 0 &&
            iv[4] === Math.fround(ux) && iv[5] === Math.fround(uy) && iv[6] === Math.fround(uz) && iv[7] === 0 &&
            iv[8] === Math.fround(bx) && iv[9] === Math.fround(by) && iv[10] === Math.fround(bz) && iv[11] === 0 &&
            iv[12] === Math.fround(px) && iv[13] === Math.fround(py) && iv[14] === Math.fround(pz) && iv[15] === 1
        ) return;

        iv[0] = rx; iv[1] = 0; iv[2] = rz; iv[3] = 0;
        iv[4] = ux; iv[5] = uy; iv[6] = uz; iv[7] = 0;
        iv[8] = bx; iv[9] = by; iv[10] = bz; iv[11] = 0;
        iv[12] = px; iv[13] = py; iv[14] = pz; iv[15] = 1;

        const v = this._view;
        v[0] = rx; v[1] = ux; v[2] = bx; v[3] = 0;
        v[4] = 0; v[5] = uy; v[6] = by; v[7] = 0;
        v[8] = rz; v[9] = uz; v[10] = bz; v[11] = 0;
        v[12] = -(rx * px + rz * pz);
        v[13] = -(ux * px + uy * py + uz * pz);
        v[14] = -(bx * px + by * py + bz * pz);
        v[15] = 1;

        this.dirty = true;
        if (this.onActivity) this.onActivity();
    }
}
