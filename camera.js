import { mat4, vec3 } from 'https://unpkg.com/wgpu-matrix@3.4.0/dist/3.x/wgpu-matrix.module.js'
import { renderUniformsValues, renderUniformsViews } from './common.js?v=20261212f'

export class Camera {
    constructor (canvasElement) {
        this.mode = 'orbit'

        this.isDragging = false
        this.prevX = 0
        this.prevY = 0
        this.fov = 0

        this.currentXtheta = 0
        this.currentYtheta = 0
        this.maxYTheta = 0
        this.minYTheta = 0
        this.orbitSensitivity = 0.005
        this.currentDistance = 0
        this.maxDistance = 0
        this.minDistance = 0
        this.target = []
        this.zoomRate = 0

        this.yaw = 0
        this.pitch = 0
        this.mouseSensitivity = 0.005
        this.position = [0, 0, 0]
        this.forward = [0, 0, -1]
        this.right = [1, 0, 0]
        this.up = [0, 1, 0]
        this.moveSpeed = 80.0
        this.fastMoveSpeed = 320.0
        this.dirty = true
        this._mat = new Float32Array(16)
        this._view = new Float32Array(16)
        this._invView = new Float32Array(16)
        this._pos4 = new Float32Array(4)
        this._target3 = new Float32Array(3)
        this._move3 = new Float32Array(3)
        this._step3 = new Float32Array(3)
        this._right3 = new Float32Array(3)
        this._up3 = new Float32Array(3)
        this._home4 = [0, 0, 0, 1]
        this._worldUp = [0, 1, 0]
        this._distVec = [0, 0, 0]

        this.keys = {
            forward: false,
            backward: false,
            left: false,
            right: false,
            up: false,
            down: false,
            fast: false
        }

        canvasElement.addEventListener("mousedown", (event) => {
            event.preventDefault();
            this.isDragging = true;
            this.prevX = event.clientX;
            this.prevY = event.clientY;
            if (this.mode === 'coolcal') {
                canvasElement.requestPointerLock();
            }
        });

        canvasElement.addEventListener("wheel", (event) => {
            event.preventDefault();
            const scrollDelta = event.deltaY;

            if (this.mode === 'orbit') {
                this.currentDistance += ((scrollDelta > 0) ? 1 : -1) * this.zoomRate;
                if (this.currentDistance < this.minDistance) this.currentDistance = this.minDistance;
                this.recalculateView();
            } else {
                const moveDirection = vec3.scale(this.forward, -scrollDelta * 0.1);
                this.position = vec3.add(this.position, moveDirection);
                this.recalculateView();
            }
        }, { passive: false });

        canvasElement.addEventListener("mousemove", (event) => {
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
                    this.currentYtheta += this.orbitSensitivity * deltaY;
                    if (this.currentYtheta > this.maxYTheta) this.currentYtheta = this.maxYTheta;
                    if (this.currentYtheta < this.minYTheta) this.currentYtheta = this.minYTheta;
                    this.recalculateView();
                } else {
                    this.yaw -= deltaX * this.mouseSensitivity;
                    this.pitch -= deltaY * this.mouseSensitivity;
                    this.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.pitch));
                    this.updateVectors();
                    this.recalculateView();
                }
            }
        });

        canvasElement.addEventListener("mouseup", (event) => {
            this.isDragging = false;
            if (this.mode === 'coolcal' && document.pointerLockElement === canvasElement) {
                document.exitPointerLock();
            }
        });

        canvasElement.addEventListener("contextmenu", (event) => {
            event.preventDefault();
        });

        document.addEventListener("keydown", (event) => {
            if (this.mode !== 'coolcal') return;

            if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'KeyW', 'KeyS', 'KeyA', 'KeyD', 'Space', 'ShiftLeft', 'KeyC', 'ControlLeft'].includes(event.code)) {
                event.preventDefault();
            }

            switch(event.code) {
                case 'ArrowUp':
                case 'KeyW':
                    this.keys.forward = true;
                    break;
                case 'ArrowDown':
                case 'KeyS':
                    this.keys.backward = true;
                    break;
                case 'ArrowLeft':
                case 'KeyA':
                    this.keys.right = true;
                    break;
                case 'ArrowRight':
                case 'KeyD':
                    this.keys.left = true;
                    break;
                case 'Space':
                    this.keys.up = true;
                    break;
                case 'ShiftLeft':
                case 'KeyC':
                    this.keys.down = true;
                    break;
                case 'ControlLeft':
                    this.keys.fast = true;
                    break;
            }
        });

        document.addEventListener("keyup", (event) => {
            switch(event.code) {
                case 'ArrowUp':
                case 'KeyW':
                    this.keys.forward = false;
                    break;
                case 'ArrowDown':
                case 'KeyS':
                    this.keys.backward = false;
                    break;
                case 'ArrowLeft':
                case 'KeyA':
                    this.keys.right = false;
                    break;
                case 'ArrowRight':
                case 'KeyD':
                    this.keys.left = false;
                    break;
                case 'Space':
                    this.keys.up = false;
                    break;
                case 'ShiftLeft':
                case 'KeyC':
                    this.keys.down = false;
                    break;
                case 'ControlLeft':
                    this.keys.fast = false;
                    break;
            }
        });
    }

    setCameraMode(mode) {
        this.mode = mode;
    }

    reset(canvasElement, initDistance, target, fov, zoomRate) {
        this.fov = fov;
        this.target = target;
        this.zoomRate = zoomRate;

        this.currentXtheta = 0.75 + Math.PI;
        this.currentYtheta = -Math.PI / 9;
        this.maxYTheta = 0;
        this.minYTheta = -0.99 * Math.PI / 2;
        this.orbitSensitivity = 0.005;
        this.currentDistance = initDistance;
        this.minDistance = 0.1 * initDistance;

        var mat = mat4.identity();
        mat4.translate(mat, target, mat);
        mat4.rotateY(mat, this.currentXtheta, mat);
        mat4.rotateX(mat, this.currentYtheta, mat);
        mat4.translate(mat, [0, 0, initDistance], mat);
        var originalPosition = mat4.multiply(mat, [0, 0, 0, 1]);

        this.position = [originalPosition[0], originalPosition[1], originalPosition[2]];

        const dirToTarget = vec3.normalize(vec3.subtract(target, this.position));
        this.yaw = Math.atan2(dirToTarget[0], dirToTarget[2]);
        this.pitch = Math.asin(-dirToTarget[1]) - Math.PI / 4;

        this.pitch = Math.max(-Math.PI / 2 + 0.01, Math.min(Math.PI / 2 - 0.01, this.pitch));
        this.updateVectors();

        const aspect = canvasElement.clientWidth / canvasElement.clientHeight;
        const projection = mat4.perspective(fov, aspect, 0.1, 50000);
        renderUniformsViews.projection_matrix.set(projection);
        renderUniformsViews.inv_projection_matrix.set(mat4.inverse(projection));
        this.recalculateView();
    }

    updateVectors() {
        this.forward[0] = Math.cos(this.pitch) * Math.sin(this.yaw)
        this.forward[1] = Math.sin(this.pitch)
        this.forward[2] = Math.cos(this.pitch) * Math.cos(this.yaw)

        vec3.cross(this._worldUp, this.forward, this._right3)
        vec3.normalize(this._right3, this._right3)
        this.right[0] = this._right3[0]
        this.right[1] = this._right3[1]
        this.right[2] = this._right3[2]

        vec3.cross(this.forward, this.right, this._up3)
        vec3.normalize(this._up3, this._up3)
        this.up[0] = this._up3[0]
        this.up[1] = this._up3[1]
        this.up[2] = this._up3[2]
    }

    update(deltaTime) {
        if (this.mode !== 'coolcal') return;

        if (!this.keys.forward && !this.keys.backward && !this.keys.right && !this.keys.left && !this.keys.up && !this.keys.down) {
            return;
        }

        const currentSpeed = this.keys.fast ? this.fastMoveSpeed : this.moveSpeed
        const moveDistance = currentSpeed * deltaTime

        const move = this._move3
        move[0] = 0; move[1] = 0; move[2] = 0

        if (this.keys.forward) {
            vec3.scale(this.forward, moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }
        if (this.keys.backward) {
            vec3.scale(this.forward, -moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }
        if (this.keys.right) {
            vec3.scale(this.right, moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }
        if (this.keys.left) {
            vec3.scale(this.right, -moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }
        if (this.keys.up) {
            vec3.scale(this._worldUp, moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }
        if (this.keys.down) {
            vec3.scale(this._worldUp, -moveDistance, this._step3)
            vec3.add(move, this._step3, move)
        }

        vec3.add(this.position, move, this._target3)
        this.position[0] = this._target3[0]
        this.position[1] = this._target3[1]
        this.position[2] = this._target3[2]

        if (vec3.length(move) > 0) {
            this.recalculateView()
        }
    }

    consumeDirty() {
        const wasDirty = this.dirty;
        this.dirty = false;
        return wasDirty;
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

            mat4.lookAt(
                this.position,
                this.target,
                this._worldUp,
                this._view,
            );
        } else {
            vec3.add(this.position, this.forward, this._target3);
            mat4.lookAt(
                this.position,
                this._target3,
                this.up,
                this._view,
            );
        }

        renderUniformsViews.view_matrix.set(this._view);
        mat4.inverse(this._view, this._invView);
        renderUniformsViews.inv_view_matrix.set(this._invView);
        this.dirty = true;
    }
}
