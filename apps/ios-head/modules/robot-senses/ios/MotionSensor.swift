import CoreMotion
import Foundation

/// CoreMotion accelerometer stream emitting filtered accel magnitude and jolt [0, 1].
final class MotionSensor {
  /// Emits (accelMagG, jolt, pitchDeg, rollDeg).
  var onImu: ((Double, Double, Double, Double) -> Void)?

  private let manager = CMMotionManager()
  private let opQueue: OperationQueue = {
    let q = OperationQueue()
    q.name = "dev.salaryman.robotbrain.motion"
    q.maxConcurrentOperationCount = 1
    return q
  }()

  func start(hz: Double = 10.0) {
    stop()
    guard manager.isDeviceMotionAvailable else { return }
    manager.deviceMotionUpdateInterval = 1.0 / max(1.0, hz)
    manager.startDeviceMotionUpdates(to: opQueue) { [weak self] motion, _ in
      guard let self, let m = motion else { return }
      let ax = m.gravity.x + m.userAcceleration.x
      let ay = m.gravity.y + m.userAcceleration.y
      let az = m.gravity.z + m.userAcceleration.z
      let accelMag = (ax * ax + ay * ay + az * az).squareRoot()
      let userMag = (
        m.userAcceleration.x * m.userAcceleration.x +
        m.userAcceleration.y * m.userAcceleration.y +
        m.userAcceleration.z * m.userAcceleration.z
      ).squareRoot()
      let jolt = min(1.0, max(0.0, userMag / 1.5))
      let pitchDeg = m.attitude.pitch * 180.0 / .pi
      let rollDeg = m.attitude.roll * 180.0 / .pi
      self.onImu?(accelMag, jolt, pitchDeg, rollDeg)
    }
  }

  func stop() {
    if manager.isDeviceMotionActive {
      manager.stopDeviceMotionUpdates()
    }
  }
}
