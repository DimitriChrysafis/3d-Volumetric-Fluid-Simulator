import { mat4, vec3 } from 'https://unpkg.com/wgpu-matrix@3.4.0/dist/3.x/wgpu-matrix.module.js'
import { renderUniformsViews } from './common.js?v=20261216b'

const MAX_PITCH = 1.53; // ~87.7 deg (shared by Orbit and Free Fly for zero-snap transitions)
const DEFAULT_FLY_SPEED = 140.0;
const MIN_FLY_SPEED = 10.0;
const MAX_FLY_SPEED = 400.0;
const FLY_BOOST_MULT = 3.0;

export class Camera {
    constructor(canvasElement) {
        this.canvasElement = canvasElement;
        this.mode = 'orbit';
        this.isLocked = false;
        this.onPointerDown = null;
        this.onWheel = null;
        this.onStateChange = null;
        this.onLockError = null;
        this.onLockedClick = null;

        this.isDragging = false;
        this.isPanning = false;
        this.prevX = 0;
        this.prevY = 0;
        this.fov = 45 * Math.PI / 180;

        this.currentXtheta = 0;
        this.currentYtheta = -0.5;
        this.maxYTheta = MAX_PITCH;
        this.minYTheta = -MAX_PITCH;
        this.orbitSensitivity = 0.0055;
        this.currentDistance = 300;
        this.minDistance = 28;
        this.maxDistance = 900;
        this.target = [0, 0, 0];
        this.zoomRate = 10;

        // Right-handed FPS Free-Fly state (yaw=0, pitch=0 faces -Z)
        this.yaw = 0;
        this.pitch = 0;
        this.mouseSensitivity = 0.0024;
        this.position = [0, 0, 0];
        this.forward = [0, 0, -1];
        this.right = [1, 0, 0];
        this.up = [0, 1, 0];
        this.velocity = [0, 0, 0];
        this.flyBaseSpeed = DEFAULT_FLY_SPEED;
        this.orbitMoveSpeed = 120.0;
        this.orbitFastSpeed = 280.0;
        this.dirty = true;

        this._ignoreMoveEvents = 0;
        this._lockTimeMs = 0;
        this._lastErrorMs = 0;

        this._mat = new Float32Array(16);
        this._view = new Float32Array(16);
        this._invView = new Float32Array(16);
        this._proj = new Float32Array(16);
        this._invProj = new Float32Array(16);
        this._pos4 = new Float32Array(4);
        this._target3 = new Float32Array(3);
        this._home4 = [0, 0, 0, 1];
        this._worldUp = [0, 1, 0];
        this._distVec = [0, 0, 0];

        this.keys = {
            forward: false,
            backward: false,
            left: false,
            right: false,
            up: false,
            down: false,
            fast: false,
        };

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
            if (event.button === 2 || event.button === 1 || event.shiftKey) {
                this.isPanning = true;
                this.isDragging = false;
                return;
            }

            this.isDragging = true;
            this.isPanning = false;
        });

        canvasElement.addEventListener('wheel', (event) => {
            if (this.onWheel && this.onWheel(event) === true) {
                event.preventDefault();
                return;
            }
            event.preventDefault();
            const rawDy = event.deltaMode === 1 ? event.deltaY * 16 : event.deltaY;
            const dy = Math.max(-120, Math.min(120, rawDy));

            if (this.mode === 'fly') {
                this.flyBaseSpeed = Math.max(
                    MIN_FLY_SPEED,
                    Math.min(MAX_FLY_SPEED, this.flyBaseSpeed * Math.exp(-dy * 0.0013))
                );
                this._notifyState();
            } else {
                const factor = Math.exp(dy * 0.0013);
                this.currentDistance = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance * factor));
                this.recalculateView();
            }
        }, { passive: false });

        window.addEventListener('mousemove', (event) => {
            if (this.mode === 'fly') {
                if (this.isLocked) {
                    const dx = event.movementX || 0;
                    const dy = event.movementY || 0;
                    if (this._ignoreMoveEvents > 0) {
                        this._ignoreMoveEvents--;
                        return;
                    }
                    if (performance.now() - this._lockTimeMs < 120 && (Math.abs(dx) > 250 || Math.abs(dy) > 250)) {
                        return;
                    }
                    const cdx = Math.max(-200, Math.min(200, dx));
                    const cdy = Math.max(-200, Math.min(200, dy));
                    if (cdx === 0 && cdy === 0) return;
                    this.yaw -= cdx * this.mouseSensitivity;
                    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch - cdy * this.mouseSensitivity));
                    this.updateVectors();
                    this.recalculateView();
                } else if (this.isDragging) {
                    const dx = event.clientX - this.prevX;
                    const dy = event.clientY - this.prevY;
                    this.prevX = event.clientX;
                    this.prevY = event.clientY;
                    this.yaw -= dx * this.mouseSensitivity;
                    this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch - dy * this.mouseSensitivity));
                    this.updateVectors();
                    this.recalculateView();
                }
                return;
            }

            if (this.isPanning) {
                const dx = event.clientX - this.prevX;
                const dy = event.clientY - this.prevY;
                this.prevX = event.clientX;
                this.prevY = event.clientY;
                this.panByPixels(dx, dy);
                return;
            }

            if (this.isDragging) {
                const currentX = event.clientX;
                const currentY = event.clientY;
                const deltaX = this.prevX - currentX;
                const deltaY = this.prevY - currentY;
                this.prevX = currentX;
                this.prevY = currentY;

                this.currentXtheta += this.orbitSensitivity * deltaX;
                this.currentYtheta = Math.max(this.minYTheta, Math.min(this.maxYTheta, this.currentYtheta + this.orbitSensitivity * deltaY));
                this.recalculateView();
            }
        });

        window.addEventListener('mouseup', () => {
            this.isDragging = false;
            this.isPanning = false;
        });

        document.addEventListener('pointerlockchange', () => {
            const locked = document.pointerLockElement === canvasElement;
            if (locked === this.isLocked) return;
            this.isLocked = locked;
            this.isDragging = false;
            this.isPanning = false;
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

        document.addEventListener('keydown', (event) => {
            const tgt = event.target;
            const isTextInput = tgt && tgt.tagName === 'INPUT' && tgt.type !== 'checkbox' && tgt.type !== 'button' && tgt.type !== 'range';
            const isSelect = tgt && tgt.tagName === 'SELECT';

            if (!this.isLocked && (isTextInput || (isSelect && this.mode !== 'fly'))) return;
            if (this.isLocked && (isTextInput || isSelect)) {
                this.focusCanvas();
            } else if (this.mode === 'fly' && isSelect) {
                this.focusCanvas();
            }

            if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space', 'PageUp', 'PageDown'].includes(event.code)) {
                event.preventDefault();
                if (this.isLocked || this.mode === 'fly') {
                    event.stopPropagation();
                }
            }
            const prevFast = this.keys.fast;
            switch (event.code) {
                case 'ArrowUp':    this.keys.forward = true; break;
                case 'ArrowDown':  this.keys.backward = true; break;
                case 'ArrowLeft':  this.keys.left = true; break;
                case 'ArrowRight': this.keys.right = true; break;
                case 'Space':
                case 'PageUp':     this.keys.up = true; break;
                case 'KeyC':
                case 'PageDown':   this.keys.down = true; break;
                case 'ShiftLeft':
                case 'ShiftRight': this.keys.fast = true; break;
            }
            if (this.mode === 'fly' && this.keys.fast !== prevFast) {
                this._notifyState();
            }
        }, true);

        document.addEventListener('keyup', (event) => {
            if ((this.isLocked || this.mode === 'fly') && event.code === 'Space') {
                event.preventDefault();
                event.stopPropagation();
            }
            const prevFast = this.keys.fast;
            switch (event.code) {
                case 'ArrowUp':    this.keys.forward = false; break;
                case 'ArrowDown':  this.keys.backward = false; break;
                case 'ArrowLeft':  this.keys.left = false; break;
                case 'ArrowRight': this.keys.right = false; break;
                case 'Space':
                case 'PageUp':     this.keys.up = false; break;
                case 'KeyC':
                case 'PageDown':   this.keys.down = false; break;
                case 'ShiftLeft':
                case 'ShiftRight': this.keys.fast = false; break;
            }
            if (this.mode === 'fly' && this.keys.fast !== prevFast) {
                this._notifyState();
            }
        }, true);

        const handleFocusLoss = () => {
            this.isDragging = false;
            this.isPanning = false;
            this.clearKeys();
            this.velocity[0] = 0;
            this.velocity[1] = 0;
            this.velocity[2] = 0;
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

    clearKeys() {
        this.keys.forward = false;
        this.keys.backward = false;
        this.keys.left = false;
        this.keys.right = false;
        this.keys.up = false;
        this.keys.down = false;
        this.keys.fast = false;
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
        const active = document.activeElement;
        if (active && active !== this.canvasElement && typeof active.blur === 'function') {
            active.blur();
        }
        if (this.canvasElement && typeof this.canvasElement.focus === 'function') {
            this.canvasElement.focus({ preventScroll: true });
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
            const p = el.requestPointerLock({ unadjustedMovement: true });
            if (p && typeof p.then === 'function') await p;
        } catch {
            try {
                const p2 = el.requestPointerLock();
                if (p2 && typeof p2.then === 'function') await p2;
            } catch {
                this._emitLockError();
            }
        }
    }

    exitFlyLock() {
        if (document.pointerLockElement === this.canvasElement && document.exitPointerLock) {
            document.exitPointerLock();
        }
    }

    syncFlyFromOrbit() {
        // Ensure orbit position & _invView are fresh before reading camera basis
        const prev = this.mode;
        this.mode = 'orbit';
        this.recalculateView();
        this.mode = prev;

        let fx = -this._invView[8];
        let fy = -this._invView[9];
        let fz = -this._invView[10];
        const flen = Math.hypot(fx, fy, fz) || 1;
        fx /= flen; fy /= flen; fz /= flen;

        this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, Math.asin(Math.max(-1, Math.min(1, fy)))));
        this.yaw = Math.atan2(-fx, -fz);
        this.updateVectors();
    }

    syncOrbitFromFly() {
        const dist = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance));
        this.target[0] = this.position[0] + this.forward[0] * dist;
        this.target[1] = this.position[1] + this.forward[1] * dist;
        this.target[2] = this.position[2] + this.forward[2] * dist;
        this.currentDistance = dist;
        this.currentXtheta = this.yaw;
        this.currentYtheta = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, this.pitch));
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
        this.velocity[0] = 0;
        this.velocity[1] = 0;
        this.velocity[2] = 0;
        this.clearKeys();
        this.isDragging = false;
        this.isPanning = false;

        if (next === 'orbit') {
            this.exitFlyLock();
        } else if (lock) {
            this.requestFlyLock();
        }
        this.recalculateView();
        this._notifyState();
    }

    setCameraMode(mode, opts) {
        this.setMode(mode, opts);
    }

    setProjection(canvasElement, fov) {
        this.fov = fov;
        const aspect = Math.max(0.1, canvasElement.clientWidth / Math.max(1, canvasElement.clientHeight));
        const near = 0.5;
        const fy = 1.0 / Math.tan(fov * 0.5);
        const fx = fy / aspect;
        const p = this._proj;
        p.fill(0);
        p[0] = fx; p[5] = fy; p[11] = -1.0; p[14] = near;
        const ip = this._invProj;
        ip.fill(0);
        ip[0] = 1.0 / fx; ip[5] = 1.0 / fy; ip[11] = 1.0 / near; ip[14] = -1.0;
        renderUniformsViews.projection_matrix.set(p);
        renderUniformsViews.inv_projection_matrix.set(ip);
        this.dirty = true;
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

    reset(canvasElement, initDistance, target, fov, zoomRate, xTheta = 0.56 + Math.PI, yTheta = -0.52) {
        const prevMode = this.mode;
        this.fov = fov;
        this.target = [target[0], target[1], target[2]];
        this.zoomRate = zoomRate;
        this.currentXtheta = xTheta;
        this.currentYtheta = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, yTheta));
        this.currentDistance = Math.max(28, Math.min(900, initDistance));
        this.minDistance = 28;
        this.maxDistance = 900;
        this.velocity[0] = 0;
        this.velocity[1] = 0;
        this.velocity[2] = 0;
        this.clearKeys();
        this.isDragging = false;
        this.isPanning = false;

        this.setProjection(canvasElement, fov);
        this.mode = 'orbit';
        this.recalculateView();

        let dx = this.target[0] - this.position[0];
        let dy = this.target[1] - this.position[1];
        let dz = this.target[2] - this.position[2];
        const dlen = Math.hypot(dx, dy, dz) || 1;
        dx /= dlen; dy /= dlen; dz /= dlen;

        this.pitch = Math.max(-MAX_PITCH, Math.min(MAX_PITCH, Math.asin(Math.max(-1, Math.min(1, dy)))));
        this.yaw = Math.atan2(-dx, -dz);
        this.updateVectors();

        this.mode = prevMode;
        this.recalculateView();
        this._notifyState();
    }

    updateVectors() {
        const cp = Math.cos(this.pitch);
        const sp = Math.sin(this.pitch);
        const cy = Math.cos(this.yaw);
        const sy = Math.sin(this.yaw);

        this.forward[0] = -sy * cp;
        this.forward[1] =  sp;
        this.forward[2] = -cy * cp;

        this.right[0] =  cy;
        this.right[1] =  0;
        this.right[2] = -sy;

        this.up[0] = sy * sp;
        this.up[1] = cp;
        this.up[2] = cy * sp;
    }

    update(deltaTime) {
        const dtC = Math.min(deltaTime, 0.05);
        const iF = (this.keys.forward ? 1 : 0) - (this.keys.backward ? 1 : 0);
        const iR = (this.keys.right ? 1 : 0) - (this.keys.left ? 1 : 0);
        const iU = (this.keys.up ? 1 : 0) - (this.keys.down ? 1 : 0);
        const hasInput = iF !== 0 || iR !== 0 || iU !== 0;

        if (this.mode === 'fly') {
            const vMag = Math.hypot(this.velocity[0], this.velocity[1], this.velocity[2]);
            if (!hasInput && vMag === 0) return;

            let wx = this.forward[0] * iF + this.right[0] * iR;
            let wy = this.forward[1] * iF + iU;
            let wz = this.forward[2] * iF + this.right[2] * iR;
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
                this.velocity[0] = 0;
                this.velocity[1] = 0;
                this.velocity[2] = 0;
                return;
            }

            this.position[0] = Math.max(-250, Math.min(478, this.position[0] + this.velocity[0] * dtC));
            this.position[1] = Math.max(-200, Math.min(496, this.position[1] + this.velocity[1] * dtC));
            this.position[2] = Math.max(-409, Math.min(409, this.position[2] + this.velocity[2] * dtC));
            this.recalculateView();
            return;
        }

        if (!hasInput) return;

        const speed = (this.keys.fast ? this.orbitFastSpeed : this.orbitMoveSpeed) * dtC;
        let fx = -this._invView[8], fz = -this._invView[10];
        const flen = Math.hypot(fx, fz) || 1;
        fx /= flen; fz /= flen;
        let rx = this._invView[0], rz = this._invView[2];
        const rlen = Math.hypot(rx, rz) || 1;
        rx /= rlen; rz /= rlen;

        let wx = fx * iF + rx * iR;
        let wy = iU;
        let wz = fz * iF + rz * iR;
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
        if (this.mode === 'fly') {
            vec3.add(this.position, this.forward, this._target3);
            mat4.lookAt(this.position, this._target3, this.up, this._view);
        } else {
            const mat = mat4.identity(this._mat);
            mat4.translate(mat, this.target, mat);
            mat4.rotateY(mat, this.currentXtheta, mat);
            mat4.rotateX(mat, this.currentYtheta, mat);
            this._distVec[2] = this.currentDistance;
            mat4.translate(mat, this._distVec, mat);
            mat4.multiply(mat, this._home4, this._pos4);
            this.position[0] = this._pos4[0];
            this.position[1] = this._pos4[1];
            this.position[2] = this._pos4[2];

            mat4.lookAt(this.position, this.target, this._worldUp, this._view);
        }

        mat4.inverse(this._view, this._invView);
        renderUniformsViews.view_matrix.set(this._view);
        renderUniformsViews.inv_view_matrix.set(this._invView);
        this.dirty = true;
    }
}
