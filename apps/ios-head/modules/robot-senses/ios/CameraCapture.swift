import AVFoundation
import CoreImage
import Foundation
import UIKit

/// Throttled native front-camera capture producing 320x240 base64 JPEG frames for /ws/head.
final class CameraCapture: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
  struct Options {
    var fps: Double = 3.0
    var width: Int = 320
    var height: Int = 240
    var jpegQuality: CGFloat = 0.68
  }

  /// Emits (base64Jpeg, width, height).
  var onFrame: ((String, Int, Int) -> Void)?

  private let queue = DispatchQueue(label: "dev.salaryman.robotbrain.camera")
  private let ciContext = CIContext(options: nil)
  private var session: AVCaptureSession?
  private var options = Options()
  private var lastEmit: CFTimeInterval = 0

  func start(_ opts: Options) throws {
    try queue.sync {
      stopLocked()
      options = opts
      let session = AVCaptureSession()
      session.sessionPreset = .low

      guard
        let device = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .front),
        let input = try? AVCaptureDeviceInput(device: device),
        session.canAddInput(input)
      else {
        throw NSError(
          domain: "RobotSenses.Camera",
          code: 1,
          userInfo: [NSLocalizedDescriptionKey: "Front camera unavailable"]
        )
      }
      session.addInput(input)

      let output = AVCaptureVideoDataOutput()
      output.alwaysDiscardsLateVideoFrames = true
      output.videoSettings = [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA
      ]
      output.setSampleBufferDelegate(self, queue: queue)
      guard session.canAddOutput(output) else {
        throw NSError(
          domain: "RobotSenses.Camera",
          code: 2,
          userInfo: [NSLocalizedDescriptionKey: "Cannot attach camera output"]
        )
      }
      session.addOutput(output)
      self.session = session
      self.lastEmit = 0
      session.startRunning()
    }
  }

  func stop() {
    queue.sync { stopLocked() }
  }

  private func stopLocked() {
    session?.stopRunning()
    session = nil
  }

  func captureOutput(
    _ output: AVCaptureOutput,
    didOutput sampleBuffer: CMSampleBuffer,
    from connection: AVCaptureConnection
  ) {
    let now = CACurrentMediaTime()
    let minInterval = 1.0 / max(0.5, options.fps)
    guard now - lastEmit >= minInterval else { return }
    lastEmit = now

    guard let pixelBuffer = CMSampleBufferGetImageBuffer(sampleBuffer) else { return }
    let ciImage = CIImage(cvPixelBuffer: pixelBuffer)
    let targetW = CGFloat(options.width)
    let targetH = CGFloat(options.height)
    let scaleX = targetW / max(1, ciImage.extent.width)
    let scaleY = targetH / max(1, ciImage.extent.height)
    let scaled = ciImage.transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
    guard let cgImg = ciContext.createCGImage(scaled, from: CGRect(x: 0, y: 0, width: targetW, height: targetH)) else {
      return
    }
    let uiImg = UIImage(cgImage: cgImg)
    guard let jpeg = uiImg.jpegData(compressionQuality: options.jpegQuality) else { return }
    onFrame?(jpeg.base64EncodedString(), options.width, options.height)
  }
}
