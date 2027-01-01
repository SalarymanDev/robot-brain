import AVFoundation
import Foundation

/// Microphone in, speaker out, through one AVAudioEngine with Apple's voice processing on, so the
/// microphone doesn't hear the robot's own voice (echo cancellation) and background noise is
/// reduced.
///
/// - Microphone: converted to 16-bit mono PCM at `micSampleRate` and handed over in `chunkMs`
///   pieces, with the level of each piece.
/// - Speaker: 16-bit mono PCM chunks at `speakerSampleRate` are queued and played in order;
///   `flush()` drops everything queued at once (for barge-in).
///
/// All state lives on one serial queue; the engine's tap thread only converts and hands over.
final class VoiceAudio {
  struct Options {
    var micSampleRate: Double = 16_000
    var chunkMs: Double = 40
    var speakerSampleRate: Double = 24_000
    var echoCancellation = true
    /// false: speaker only (no microphone, no permission, no voice processing), e.g. previews.
    var microphone = true
  }

  enum Failure: Error, CustomStringConvertible {
    case noMicrophone
    case noPermission
    case format(String)

    var description: String {
      switch self {
      case .noMicrophone: return "No microphone input is available"
      case .noPermission: return "Microphone permission has not been granted"
      case let .format(detail): return "Audio format problem: \(detail)"
      }
    }
  }

  /// Base64 PCM chunk and its level in dBFS.
  var onMic: ((String, Double) -> Void)?
  /// "started" when queued audio begins, "drained" when it has all played, "flushed" when dropped.
  var onPlayback: ((String) -> Void)?
  /// "running", "interrupted", "restarted", "stopped", or "error" with a message.
  var onState: ((String, String?) -> Void)?

  private let queue = DispatchQueue(label: "dev.salaryman.robotbrain.voice-audio")
  private var options = Options()
  private var engine: AVAudioEngine?
  private var player: AVAudioPlayerNode?
  private var converter: AVAudioConverter?
  private var micFormat: AVAudioFormat?
  private var speakerFormat: AVAudioFormat?
  private var pendingMic = Data()
  private var chunkBytes = 1280
  private var queuedBuffers = 0
  private var playing = false
  /// Bumped on flush/stop so completion callbacks of dropped buffers are ignored.
  private var generation = 0
  private var observers: [NSObjectProtocol] = []
  /// The microphone's hardware format when the engine was built.
  private var inFormat: AVAudioFormat?
  /// Recent configuration changes, to stop rather than loop if they never settle.
  private var recentChanges: [Date] = []

  var isRunning: Bool { queue.sync { engine?.isRunning ?? false } }

  // MARK: - Lifecycle

  func start(_ opts: Options) throws {
    try queue.sync {
      teardown()
      options = opts
      recentChanges = []
      try configureSession()
      try buildEngine()
      observe()
    }
    onState?("running", nil)
  }

  func stop() {
    queue.sync {
      teardown()
      try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }
    onState?("stopped", nil)
  }

  // MARK: - Speaker

  /// Queue base64 16-bit mono PCM at `speakerSampleRate`.
  func enqueue(base64: String) {
    guard let data = Data(base64Encoded: base64), data.count >= 2 else { return }
    queue.async { [weak self] in self?.schedule(data) }
  }

  /// Drop everything queued or playing now.
  func flush() {
    queue.async { [weak self] in
      guard let self else { return }
      self.generation += 1
      self.queuedBuffers = 0
      self.player?.stop()
      if self.playing {
        self.playing = false
        self.onPlayback?("flushed")
      }
    }
  }

  func info() -> [String: Any] {
    let session = AVAudioSession.sharedInstance()
    return queue.sync {
      [
        "running": engine?.isRunning ?? false,
        "echoCancellation": options.microphone
          ? (engine?.inputNode.isVoiceProcessingEnabled ?? false) : false,
        "hardwareSampleRate": session.sampleRate,
        "ioBufferMs": session.ioBufferDuration * 1000,
        "inputLatencyMs": session.inputLatency * 1000,
        "outputLatencyMs": session.outputLatency * 1000,
        "inputs": session.currentRoute.inputs.map { $0.portType.rawValue },
        "outputs": session.currentRoute.outputs.map { $0.portType.rawValue },
        "playing": playing,
      ]
    }
  }

  // MARK: - Setup (on `queue`)

  private func configureSession() throws {
    let session = AVAudioSession.sharedInstance()
    if !options.microphone {
      // Speaker only: plain playback, at the media volume.
      try session.setCategory(.playback, mode: .spokenAudio)
      try session.setActive(true)
      return
    }
    if !micPermissionGranted() { throw Failure.noPermission }
    // voiceChat mode + defaultToSpeaker: the loudspeaker (the phone is docked, not at an ear).
    try session.setCategory(.playAndRecord, mode: .voiceChat, options: [.defaultToSpeaker])
    try session.setPreferredIOBufferDuration(0.01)
    try session.setActive(true)
  }

  private func buildEngine() throws {
    if !options.microphone {
      try buildSpeakerOnlyEngine()
      return
    }
    let engine = AVAudioEngine()
    let input = engine.inputNode
    if options.echoCancellation {
      // Turns voice processing on for both the input and the output node.
      try input.setVoiceProcessingEnabled(true)
      if #available(iOS 17.0, *) {
        // Don't turn down other apps' audio more than needed.
        input.voiceProcessingOtherAudioDuckingConfiguration = .init(
          enableAdvancedDucking: true, duckingLevel: .min)
      }
    }

    let inFormat = input.outputFormat(forBus: 0)
    guard inFormat.sampleRate > 0, inFormat.channelCount > 0 else { throw Failure.noMicrophone }
    guard
      let micFormat = AVAudioFormat(
        commonFormat: .pcmFormatInt16, sampleRate: options.micSampleRate, channels: 1,
        interleaved: true),
      let converter = AVAudioConverter(from: inFormat, to: micFormat),
      let speakerFormat = AVAudioFormat(
        standardFormatWithSampleRate: options.speakerSampleRate, channels: 1)
    else { throw Failure.format("\(inFormat) → \(options.micSampleRate) Hz") }
    converter.downmix = true

    let player = AVAudioPlayerNode()
    engine.attach(player)
    engine.connect(player, to: engine.mainMixerNode, format: speakerFormat)

    self.chunkBytes = max(2, Int(options.micSampleRate * options.chunkMs / 1000) * 2)
    self.pendingMic = Data()
    self.micFormat = micFormat
    self.speakerFormat = speakerFormat
    self.converter = converter
    self.player = player
    self.engine = engine
    self.inFormat = inFormat

    // ~20 ms of hardware audio per tap callback (iOS may pick its own size).
    let tapFrames = AVAudioFrameCount(max(256, inFormat.sampleRate * 0.02))
    input.installTap(onBus: 0, bufferSize: tapFrames, format: inFormat) { [weak self] buffer, _ in
      self?.convert(buffer)
    }
    engine.prepare()
    try engine.start()
  }

  /// No input node at all: touching `inputNode` would bring up the microphone.
  private func buildSpeakerOnlyEngine() throws {
    let engine = AVAudioEngine()
    guard
      let speakerFormat = AVAudioFormat(
        standardFormatWithSampleRate: options.speakerSampleRate, channels: 1)
    else { throw Failure.format("speaker \(options.speakerSampleRate) Hz") }
    let player = AVAudioPlayerNode()
    engine.attach(player)
    engine.connect(player, to: engine.mainMixerNode, format: speakerFormat)
    self.speakerFormat = speakerFormat
    self.player = player
    self.engine = engine
    self.inFormat = nil
    self.converter = nil
    engine.prepare()
    try engine.start()
  }

  private func teardown() {
    for o in observers { NotificationCenter.default.removeObserver(o) }
    observers = []
    generation += 1
    queuedBuffers = 0
    playing = false
    if let engine {
      if options.microphone { engine.inputNode.removeTap(onBus: 0) }
      player?.stop()
      engine.stop()
    }
    engine = nil
    player = nil
    converter = nil
    inFormat = nil
    pendingMic = Data()
  }

  private func observe() {
    let center = NotificationCenter.default
    observers.append(
      center.addObserver(
        forName: AVAudioSession.interruptionNotification, object: nil, queue: nil
      ) { [weak self] note in
        guard let self,
          let raw = note.userInfo?[AVAudioSessionInterruptionTypeKey] as? UInt,
          let type = AVAudioSession.InterruptionType(rawValue: raw)
        else { return }
        if type == .began {
          self.onState?("interrupted", nil)
        } else {
          self.queue.async {
            try? AVAudioSession.sharedInstance().setActive(true)
            self.resume(reason: "interruption ended")
          }
        }
      })
    if let engine {
      observers.append(
        center.addObserver(
          forName: .AVAudioEngineConfigurationChange, object: engine, queue: nil
        ) { [weak self] _ in
          self?.queue.async { self?.configurationChanged() }
        })
    }
  }

  /// The hardware changed (route, sample rate, or our own setup settling) and the engine may
  /// have stopped. Start the same engine again; rebuild it only if the microphone format changed.
  /// Never touch the audio session here: re-activating it causes another change (and switches
  /// iOS between its media and voice-chat volumes), which is how this used to loop.
  private func configurationChanged() {
    // Still running: a change from our own setup settling. Nothing to do.
    guard let engine, !engine.isRunning else { return }
    let now = Date()
    recentChanges = recentChanges.filter { now.timeIntervalSince($0) < 10 } + [now]
    if recentChanges.count > 5 {
      teardown()
      onState?("error", "The audio setup kept changing, so listening stopped. Start again.")
      return
    }
    resume(reason: "audio route changed")
  }

  /// Get the engine running again after it stopped (on `queue`).
  private func resume(reason: String) {
    guard let engine, !engine.isRunning else { return }
    dropPlayback()
    var sameFormat = true
    if options.microphone {
      let format = engine.inputNode.outputFormat(forBus: 0)
      sameFormat =
        format.sampleRate == inFormat?.sampleRate && format.channelCount == inFormat?.channelCount
    }
    do {
      if sameFormat {
        engine.prepare()
        try engine.start()
      } else {
        teardown()
        try buildEngine()
        observe()
      }
      onState?("restarted", reason)
    } catch {
      teardown()
      onState?("error", "\(reason); restart failed: \(error)")
    }
  }

  /// Forget queued speech (the engine stopped, so the player dropped it).
  private func dropPlayback() {
    generation += 1
    queuedBuffers = 0
    if playing {
      playing = false
      onPlayback?("flushed")
    }
  }

  // MARK: - Microphone (tap thread → queue)

  private func convert(_ buffer: AVAudioPCMBuffer) {
    guard let converter, let micFormat else { return }
    let ratio = micFormat.sampleRate / buffer.format.sampleRate
    let capacity = AVAudioFrameCount(Double(buffer.frameLength) * ratio + 64)
    guard let out = AVAudioPCMBuffer(pcmFormat: micFormat, frameCapacity: capacity) else { return }
    var fed = false
    var error: NSError?
    let status = converter.convert(to: out, error: &error) { _, inputStatus in
      if fed {
        inputStatus.pointee = .noDataNow
        return nil
      }
      fed = true
      inputStatus.pointee = .haveData
      return buffer
    }
    guard status != .error, out.frameLength > 0, let samples = out.int16ChannelData else { return }
    let bytes = Data(bytes: samples[0], count: Int(out.frameLength) * 2)
    queue.async { [weak self] in self?.collect(bytes) }
  }

  private func collect(_ bytes: Data) {
    guard engine != nil else { return }
    pendingMic.append(bytes)
    while pendingMic.count >= chunkBytes {
      let chunk = Data(pendingMic.prefix(chunkBytes))
      pendingMic = Data(pendingMic.dropFirst(chunkBytes))
      onMic?(chunk.base64EncodedString(), Self.dbfs(chunk))
    }
  }

  static func dbfs(_ pcm: Data) -> Double {
    let n = pcm.count / 2
    guard n > 0 else { return -120 }
    var sum = 0.0
    pcm.withUnsafeBytes { raw in
      for i in 0..<n {
        let v = Double(raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)) / 32768
        sum += v * v
      }
    }
    let rms = (sum / Double(n)).squareRoot()
    return rms > 0 ? max(-120, 20 * log10(rms)) : -120
  }

  // MARK: - Speaker (on queue)

  private func schedule(_ data: Data) {
    guard let engine, engine.isRunning, let player, let speakerFormat else { return }
    let frames = data.count / 2
    guard let buffer = AVAudioPCMBuffer(
      pcmFormat: speakerFormat, frameCapacity: AVAudioFrameCount(frames)),
      let out = buffer.floatChannelData?[0]
    else { return }
    buffer.frameLength = AVAudioFrameCount(frames)
    data.withUnsafeBytes { raw in
      for i in 0..<frames {
        out[i] = Float(raw.loadUnaligned(fromByteOffset: i * 2, as: Int16.self)) / 32768
      }
    }
    let gen = generation
    queuedBuffers += 1
    player.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { [weak self] _ in
      self?.queue.async {
        guard let self, gen == self.generation else { return }
        self.queuedBuffers -= 1
        if self.queuedBuffers == 0, self.playing {
          self.playing = false
          self.onPlayback?("drained")
        }
      }
    }
    if !player.isPlaying { player.play() }
    if !playing {
      playing = true
      onPlayback?("started")
    }
  }
}

func micPermissionGranted() -> Bool {
  if #available(iOS 17.0, *) {
    return AVAudioApplication.shared.recordPermission == .granted
  }
  return AVAudioSession.sharedInstance().recordPermission == .granted
}
