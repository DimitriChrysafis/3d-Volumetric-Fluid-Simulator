import { mat4, vec3 } from 'https://unpkg.com/wgpu-matrix@3.4.0/dist/3.x/wgpu-matrix.module.js'
import { renderUniformsViews } from './common.js?v=20261214a'

export class Camera {
    constructor(canvasElement) {
        this.canvasElement = canvasElement;
        this.mode = 'orbit';
        this.onPointerDown = null;
        this.onWheel = null;

        this.isDragging = false;
        this.isPanning = false;
        this.prevX = 0;
        this.prevY = 0;
        this.fov = 45 * Math.PI / 180;

        this.currentXtheta = 0;
        this.currentYtheta = -0.5;
        this.maxYTheta = 0.42;
        this.minYTheta = -1.53; // ~88 deg overhead
        this.orbitSensitivity = 0.0055;
        this.currentDistance = 300;
        this.minDistance = 28;
        this.maxDistance = 900;
        this.target = [0, 0, 0];
        this.zoomRate = 10;

        this.yaw = 0;
        this.pitch = 0;
        this.mouseSensitivity = 0.005;
        this.position = [0, 0, 0];
        this.forward = [0, 0, -1];
        this.right = [1, 0, 0];
        this.up = [0, 1, 0];
        this.moveSpeed = 120.0;
        this.fastMoveSpeed = 280.0;
        this.dirty = true;

        this._mat = new Float32Array(16);
        this._view = new Float32Array(16);
        this._invView = new Float32Array(16);
        this._proj = new Float32Array(16);
        this._invProj = new Float32Array(16);
        this._pos4 = new Float32Array(4);
        this._target3 = new Float32Array(3);
        this._move3 = new Float32Array(3);
        this._step3 = new Float32Array(3);
        this._right3 = new Float32Array(3);
        this._up3 = new Float32Array(3);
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
            if (event.button === 0 && !event.shiftKey && this.onPointerDown && this.onPointerDown(event) === true) {
                event.preventDefault();
                return;
            }
            event.preventDefault();
            this.prevX = event.clientX;
            this.prevY = event.clientY;

            // Right-click, middle-click, or Shift+Left-click pans the camera freely anywhere!
            if (this.mode === 'orbit' && (event.button === 2 || event.button === 1 || event.shiftKey)) {
                this.isPanning = true;
                this.isDragging = false;
                return;
            }

            this.isDragging = true;
            this.isPanning = false;
            if (this.mode === 'coolcal') {
                canvasElement.requestPointerLock();
            }
        });

        canvasElement.addEventListener('wheel', (event) => {
            if (this.onWheel && this.onWheel(event) === true) {
                event.preventDefault();
                return;
            }
            event.preventDefault();
            const scrollDelta = event.deltaY;

            if (this.mode === 'orbit') {
                const factor = Math.exp(Math.max(-120, Math.min(120, scrollDelta)) * 0.0013);
                this.currentDistance = Math.max(this.minDistance, Math.min(this.maxDistance, this.currentDistance * factor));
                this.recalculateView();
            } else {
                const moveDirection = vec3.scale(this.forward, -scrollDelta * 0.12);
                this.position = vec3.add(this.position, moveDirection);
                this.recalculateView();
            }
        }, { passive: false });

        window.addEventListener('mousemove', (event) => {
            if (this.isPanning) {
                const dx = event.clientX - this.prevX;
                const dy = event.clientY - this.prevY;
                this.prevX = event.clientX;
                this.prevY = event.clientY;
                this.panByPixels(dx, dy);
                return;
            }

            if (this.isDragging) {
                let deltaX, deltaY;
                if (this.mode === 'coolcal' && document.pointerLockElement === canvasElement) {
                    deltaX = event.movementX;
                    deltaY = event.movementY;
                } else {
                    const currentX = event.clientX;
                    const currentY = event.clientY;
                    deltaX = this.prevX - currentX;
                    deltaY = this.prevY - currentY;
                    this.prevX = currentX;
                    this.prevY = currentY;
                }

                if (this.mode === 'orbit') {
                    this.currentXtheta += this.orbitSensitivity * deltaX;
                    this.currentYtheta = Math.max(this.minYTheta, Math.min(this.maxYTheta, this.currentYtheta + this.orbitSensitivity * deltaY));
                    this.recalculateView();
                } else {
                    this.yaw -= deltaX * this.mouseSensitivity;
                    this.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.pitch - deltaY * this.mouseSensitivity));
                    this.updateVectors();
                    this.recalculateView();
                }
            }
        });

        window.addEventListener('mouseup', () => {
            this.isDragging = false;
            this.isPanning = false;
            if (this.mode === 'coolcal' && document.pointerLockElement === canvasElement) {
                document.exitPointerLock();
            }
        });

        canvasElement.addEventListener('contextmenu', (event) => {
            event.preventDefault();
        });

        document.addEventListener('keydown', (event) => {
            if (event.target && (event.target.tagName === 'INPUT' || event.target.tagName === 'SELECT')) return;
            if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(event.code)) {
                event.preventDefault();
            }
            switch (event.code) {
                case 'ArrowUp':
                case 'KeyW': this.keys.forward = true; break;
                case 'ArrowDown':
                case 'KeyS': this.keys.backward = true; break;
                case 'ArrowLeft':
                case 'KeyA': this.keys.left = true; break;
                case 'ArrowRight':
                case 'KeyD': this.keys.right = true; break;
                case 'Space': this.keys.up = true; break;
                case 'KeyC': this.keys.down = true; break;
                case 'ShiftLeft':
                case 'ShiftRight': this.keys.fast = true; break;
            }
        });

        document.addEventListener('keyup', (event) => {
            switch (event.code) {
                case 'ArrowUp':
                case 'KeyW': this.keys.forward = false; break;
                case 'ArrowDown':
                case 'KeyS': this.keys.backward = false; break;
                case 'ArrowLeft':
                case 'KeyA': this.keys.left = false; break;
                case 'ArrowRight':
                case 'KeyD': this.keys.right = false; break;
                case 'Space': this.keys.up = false; break;
                case 'KeyC': this.keys.down = false; break;
                case 'ShiftLeft':
                case 'ShiftRight': this.keys.fast = false; break;
            }
        });

        window.addEventListener('blur', () => {
            this.isDragging = false;
            this.isPanning = false;
            this.keys.forward = false;
            this.keys.backward = false;
            this.keys.left = false;
            this.keys.right = false;
            this.keys.up = false;
            this.keys.down = false;
            this.keys.fast = false;
        });
    }

    setMode(mode) {
        this.mode = mode;
        this.recalculateView();
    }

    setCameraMode(mode) {
        this.setMode(mode);
    }

    setProjection(canvasElement, fov) {
        this.fov = fov;
        const aspect = Math.max(0.1, canvasElement.clientWidth / Math.max(1, canvasElement.clientHeight));
        mat4.perspective(fov, aspect, 0.1, 50000, this._proj);
        mat4.inverse(this._proj, this._invProj);
        renderUniformsViews.projection_matrix.set(this._proj);
        renderUniformsViews.inv_projection_matrix.set(this._invProj);
        this.dirty = true;
    }

    panByPixels(dx, dy) {
        const panScale = this.currentDistance * 0.0014;
        // Camera right and up vectors from current invView matrix columns 0 and 1
        const rx = this._invView[0], ry = this._invView[1], rz = this._invView[2];
        const ux = this._invView[4], uy = this._invView[5], uz = this._invView[6];
        this.target[0] += (-dx * rx + dy * ux) * panScale;
        this.target[1] += (-dx * ry + dy * uy) * panScale;
        this.target[2] += (-dx * rz + dy * uz) * panScale;
        this.recalculateView();
    }

    reset(canvasElement, initDistance, target, fov, zoomRate, xTheta = 0.56 + Math.PI, yTheta = -0.52) {
        this.fov = fov;
        this.target = [target[0], target[1], target[2]];
        this.zoomRate = zoomRate;
        this.currentXtheta = xTheta;
        this.currentYtheta = yTheta;
        this.currentDistance = initDistance;
        this.minDistance = 28;
        this.maxDistance = 900;

        this.setProjection(canvasElement, fov);
        this.recalculateView();

        const dirToTarget = vec3.normalize(vec3.subtract(this.target, this.position));
        this.yaw = Math.atan2(dirToTarget[0], dirToTarget[2]);
        this.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, Math.asin(Math.max(-1, Math.min(1, dirToTarget[1])))));
        this.updateVectors();
    }

    updateVectors() {
        this.forward[0] = Math.cos(this.pitch) * Math.sin(this.yaw);
        this.forward[1] = Math.sin(this.pitch);
        this.forward[2] = Math.cos(this.pitch) * Math.cos(this.yaw);

        vec3.cross(this._worldUp, this.forward, this._right3);
        vec3.normalize(this._right3, this._right3);
        this.right[0] = this._right3[0];
        this.right[1] = this._right3[1];
        this.right[2] = this._right3[2];

        vec3.cross(this.forward, this.right, this._up3);
        vec3.normalize(this._up3, this._up3);
        this.up[0] = this._up3[0];
        this.up[1] = this._up3[1];
        this.up[2] = this._up3[2];
    }

    update(deltaTime) {
        if (!this.keys.forward && !this.keys.backward && !this.keys.right && !this.keys.left && !this.keys.up && !this.keys.down) {
            return;
        }

        const speed = (this.keys.fast ? this.fastMoveSpeed : this.moveSpeed) * Math.min(deltaTime, 0.05);

        if (this.mode === 'orbit') {
            // Smooth horizontal camera-relative glide of orbit target in orbit mode!
            let fx = -this._invView[8], fz = -this._invView[10];
            const flen = Math.hypot(fx, fz) || 1;
            fx /= flen; fz /= flen;
            let rx = this._invView[0], rz = this._invView[2];
            const rlen = Math.hypot(rx, rz) || 1;
            rx /= rlen; rz /= rlen;

            if (this.keys.forward)  { this.target[0] += fx * speed; this.target[2] += fz * speed; }
            if (this.keys.backward) { this.target[0] -= fx * speed; this.target[2] -= fz * speed; }
            if (this.keys.right)    { this.target[0] += rx * speed; this.target[2] += rz * speed; }
            if (this.keys.left)     { this.target[0] -= rx * speed; this.target[2] -= rz * speed; }
            if (this.keys.up)       { this.target[1] += speed; }
            if (this.keys.down)     { this.target[1] -= speed; }
            this.recalculateView();
            return;
        }

        const move = this._move3;
        move[0] = 0; move[1] = 0; move[2] = 0;
        if (this.keys.forward)  { vec3.scale(this.forward, speed, this._step3); vec3.add(move, this._step3, move); }
        if (this.keys.backward) { vec3.scale(this.forward, -speed, this._step3); vec3.add(move, this._step3, move); }
        if (this.keys.right)    { vec3.scale(this.right, -speed, this._step3); vec3.add(move, this._step3, move); }
        if (this.keys.left)     { vec3.scale(this.right, speed, this._step3); vec3.add(move, this._step3, move); }
        if (this.keys.up)       { vec3.scale(this._worldUp, speed, this._step3); vec3.add(move, this._step3, move); }
        if (this.keys.down)     { vec3.scale(this._worldUp, -speed, this._step3); vec3.add(move, this._step3, move); }

        this.position[0] += move[0];
        this.position[1] += move[1];
        this.position[2] += move[2];
        this.recalculateView();
    }

    recalculateView() {
        if (this.mode === 'orbit') {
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
        } else {
            vec3.add(this.position, this.forward, this._target3);
            mat4.lookAt(this.position, this._target3, this.up, this._view);
        }

        mat4.inverse(this._view, this._invView);
        renderUniformsViews.view_matrix.set(this._view);
        renderUniformsViews.inv_view_matrix.set(this._invView);
        this.dirty = true;
    }
}
