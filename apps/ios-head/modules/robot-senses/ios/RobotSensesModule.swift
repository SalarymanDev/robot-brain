import AVFoundation
import ExpoModulesCore

struct AudioStartOptions: Record {
  @Field var micSampleRate: Double = 16_000
  @Field var chunkMs: Double = 40
  @Field var speakerSampleRate: Double = 24_000
  @Field var echoCancellation: Bool = true
  @Field var microphone: Bool = true
}

struct CameraStartOptions: Record {
  @Field var fps: Double = 3.0
  @Field var width: Int = 320
  @Field var height: Int = 240
}

/// Local on-device senses for Robot Brain iOS Head:
/// - Echo-cancelled 16 kHz mono PCM16 mic + 24 kHz speaker (VoiceAudio)
/// - Native front-camera 320x240 JPEG frames at 2-5 Hz (CameraCapture)
/// - CoreMotion IMU jolt/tilt sensor (MotionSensor)
public final class RobotSensesModule: Module {
  private let audio = VoiceAudio()
  private let camera = CameraCapture()
  private let motion = MotionSensor()

  public func definition() -> ModuleDefinition {
    Name("RobotSenses")

    Events("onMicAudio", "onPlayback", "onAudioState", "onVisionFrame", "onPhoneImu")

    OnCreate {
      self.audio.onMic = { [weak self] data, level in
        self?.sendEvent("onMicAudio", ["data": data, "level": level])
      }
      self.audio.onPlayback = { [weak self] state in
        self?.sendEvent("onPlayback", ["state": state])
      }
      self.audio.onState = { [weak self] state, message in
        self?.sendEvent("onAudioState", ["state": state, "message": message ?? ""])
      }
      self.camera.onFrame = { [weak self] jpegB64, width, height in
        self?.sendEvent("onVisionFrame", ["jpeg_b64": jpegB64, "width": width, "height": height])
      }
      self.motion.onImu = { [weak self] accelMag, jolt, pitchDeg, rollDeg in
        self?.sendEvent("onPhoneImu", [
          "accel_mag": accelMag,
          "jolt": jolt,
          "pitch_deg": pitchDeg,
          "roll_deg": rollDeg,
        ])
      }
    }

    OnDestroy {
      self.audio.stop()
      self.camera.stop()
      self.motion.stop()
    }

    AsyncFunction("requestMicrophonePermission") { (promise: Promise) in
      if #available(iOS 17.0, *) {
        AVAudioApplication.requestRecordPermission { granted in
          promise.resolve(granted ? "granted" : "denied")
        }
      } else {
        AVAudioSession.sharedInstance().requestRecordPermission { granted in
          promise.resolve(granted ? "granted" : "denied")
        }
      }
    }

    AsyncFunction("requestCameraPermission") { (promise: Promise) in
      AVCaptureDevice.requestAccess(for: .video) { granted in
        promise.resolve(granted ? "granted" : "denied")
      }
    }

    AsyncFunction("startAudio") { (options: AudioStartOptions) in
      var opts = VoiceAudio.Options()
      opts.micSampleRate = options.micSampleRate
      opts.chunkMs = options.chunkMs
      opts.speakerSampleRate = options.speakerSampleRate
      opts.echoCancellation = options.echoCancellation
      opts.microphone = options.microphone
      try self.audio.start(opts)
    }

    AsyncFunction("stopAudio") {
      self.audio.stop()
    }

    Function("playAudio") { (data: String) in
      self.audio.enqueue(base64: data)
    }

    Function("stopPlayback") {
      self.audio.flush()
    }

    AsyncFunction("startCamera") { (options: CameraStartOptions) in
      var opts = CameraCapture.Options()
      opts.fps = options.fps
      opts.width = options.width
      opts.height = options.height
      try self.camera.start(opts)
    }

    AsyncFunction("stopCamera") {
      self.camera.stop()
    }

    Function("startMotion") { (hz: Double) in
      self.motion.start(hz: hz)
    }

    Function("stopMotion") {
      self.motion.stop()
    }
  }
}
