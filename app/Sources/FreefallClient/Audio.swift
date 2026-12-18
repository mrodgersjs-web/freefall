import AudioToolbox
import AVFoundation
import Combine
import Foundation

/// Converts any PCM buffer to 24 kHz mono 16-bit little-endian samples.
public final class PCMConverter {
    public static let outputFormat = AVAudioFormat(commonFormat: .pcmFormatInt16, sampleRate: 24_000, channels: 1, interleaved: true)!
    let converter: AVAudioConverter
    let monoFormat: AVAudioFormat?

    public init?(from input: AVAudioFormat) {
        let isDiscrete = input.channelLayout?.layoutTag == (kAudioChannelLayoutTag_DiscreteInOrder | input.channelCount)
        if input.channelCount > 2 && !isDiscrete {
            // Non-discrete multichannel layouts (e.g. quadraphonic USB audio interfaces)
            // extract channel 0 to mono float before resampling to 24 kHz PCM16.
            guard let mono = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: input.sampleRate,
                                           channels: 1, interleaved: false),
                  let c = AVAudioConverter(from: mono, to: Self.outputFormat) else { return nil }
            monoFormat = mono
            converter = c
        } else {
            guard let c = AVAudioConverter(from: input, to: Self.outputFormat) else { return nil }
            // A discrete microphone layout has no speaker positions for a mono
            // downmix. Core Audio may return full buffers of zeros in that case.
            // Take the first input channel, leaving standard layouts unchanged.
            if input.channelCount > 1 && isDiscrete {
                c.channelMap = [0]
            }
            monoFormat = nil
            converter = c
        }
    }

    public func convert(_ buffer: AVAudioPCMBuffer) -> [Int16] {
        let source: AVAudioPCMBuffer
        if let monoFormat {
            guard let channels = buffer.floatChannelData,
                  let mono = AVAudioPCMBuffer(pcmFormat: monoFormat, frameCapacity: buffer.frameLength) else { return [] }
            mono.frameLength = buffer.frameLength
            let count = Int(buffer.frameLength)
            if buffer.format.isInterleaved {
                let stride = Int(buffer.format.channelCount)
                for i in 0..<count { mono.floatChannelData![0][i] = channels[0][i * stride] }
            } else {
                mono.floatChannelData![0].update(from: channels[0], count: count)
            }
            source = mono
        } else {
            source = buffer
        }
        let ratio = Self.outputFormat.sampleRate / source.format.sampleRate
        let capacity = AVAudioFrameCount(Double(source.frameLength) * ratio + 32)
        guard let out = AVAudioPCMBuffer(pcmFormat: Self.outputFormat, frameCapacity: capacity) else { return [] }
        var fed = false
        var err: NSError?
        converter.convert(to: out, error: &err) { _, status in
            if fed {
                status.pointee = .noDataNow
                return nil
            }
            fed = true
            status.pointee = .haveData
            return source
        }
        guard err == nil, let p = out.int16ChannelData else { return [] }
        return Array(UnsafeBufferPointer(start: p[0], count: Int(out.frameLength)))
    }
}

/// Collects samples and emits fixed-size chunks (default 40 ms at 24 kHz).
public struct PCMChunker {
    public let samplesPerChunk: Int
    var pending: [Int16] = []

    public init(chunkMs: Int = 40, sampleRate: Int = 24_000) {
        precondition((20...40).contains(chunkMs), "chunks are 20-40 ms")
        samplesPerChunk = sampleRate * chunkMs / 1000
    }

    /// Little-endian PCM16 chunks ready to send.
    public mutating func push(_ samples: [Int16]) -> [Data] {
        pending += samples
        var out: [Data] = []
        while pending.count >= samplesPerChunk {
            let chunk = pending.prefix(samplesPerChunk)
            pending.removeFirst(samplesPerChunk)
            out.append(Self.littleEndian(Array(chunk)))
        }
        return out
    }

    public mutating func flush() -> Data? {
        guard !pending.isEmpty else { return nil }
        defer { pending.removeAll() }
        return Self.littleEndian(pending)
    }

    public static func littleEndian(_ s: [Int16]) -> Data {
        var d = Data(capacity: s.count * 2)
        for v in s {
            let u = UInt16(bitPattern: v)
            d.append(UInt8(u & 0xFF))
            d.append(UInt8(u >> 8))
        }
        return d
    }
}

/// RMS level in 0...1 (dBFS -50...0 mapped linearly), drives the listening rings.
public enum AudioLevel {
    public static func rms(_ s: [Int16]) -> Double {
        guard !s.isEmpty else { return 0 }
        var sum = 0.0
        for v in s { let f = Double(v) / 32768; sum += f * f }
        return (sum / Double(s.count)).squareRoot()
    }

    public static func level(_ s: [Int16]) -> Double {
        let r = rms(s)
        guard r > 0 else { return 0 }
        let db = 20 * log10(r)
        return min(1, max(0, (db + 50) / 50))
    }
}

/// Request access without opening an audio stream.
@MainActor
public final class MicrophonePermission: ObservableObject {
    @Published public private(set) var status: AVAuthorizationStatus
    @Published public private(set) var requesting = false
    private let readStatus: () -> AVAuthorizationStatus
    private let request: () async -> Bool

    public convenience init() {
        self.init(readStatus: { MicStreamer.permission },
                  request: { await AVCaptureDevice.requestAccess(for: .audio) })
    }

    init(readStatus: @escaping () -> AVAuthorizationStatus, request: @escaping () async -> Bool) {
        self.readStatus = readStatus
        self.request = request
        status = readStatus()
    }

    public func refresh() {
        let current = readStatus()
        if current != status { status = current }
    }

    public func resolve(openSettings: () -> Void) async {
        guard !requesting else { return }
        refresh()
        guard status == .notDetermined else {
            openSettings()
            return
        }
        requesting = true
        defer { requesting = false }
        _ = await request()
        refresh()
    }
}

/// The microphone stream `AppState` drives. `MicStreamer` is the real one;
/// tests substitute a fake that records calls and feeds synthetic PCM.
public protocol MicrophoneStreaming: AnyObject {
    var onChunk: ((Data) -> Void)? { get set }
    var onLevel: ((Double) -> Void)? { get set }
    var deviceID: UInt32? { get set }
    func start() throws
    func stop()
}

/// Microphone -> 24 kHz mono PCM16 chunks. Starting it opens the mic (and may
/// prompt for permission); nothing starts it until the user holds the talk key.
public final class MicStreamer: MicrophoneStreaming {
    let engine = AVAudioEngine()
    var converter: PCMConverter?
    var chunker = PCMChunker()
    public var onChunk: ((Data) -> Void)?
    public var onLevel: ((Double) -> Void)?
    public private(set) var running = false
    /// Core Audio device to open; nil = the system default input.
    public var deviceID: UInt32?

    public init() {}

    public static var permission: AVAuthorizationStatus { AVCaptureDevice.authorizationStatus(for: .audio) }

    public func start() throws {
        guard !running else { return }
        let input = engine.inputNode
        if var id = deviceID, let unit = input.audioUnit {
            // A device that vanished since Settings listed it: keep the default.
            _ = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice, kAudioUnitScope_Global, 0,
                                     &id, UInt32(MemoryLayout<UInt32>.size))
        }
        let fmt = Self.tapFormat(hardware: input.inputFormat(forBus: 0), node: input.outputFormat(forBus: 0))
        converter = PCMConverter(from: fmt)
        input.installTap(onBus: 0, bufferSize: 1024, format: fmt) { [weak self] buf, _ in self?.handle(buf) }
        do {
            try engine.start()
        } catch {
            // Left in place, this tap makes the next start install a second
            // one on bus 0, and AVAudioEngine raises an uncaught exception.
            input.removeTap(onBus: 0)
            throw error
        }
        running = true
    }

    /// The format the microphone tap is installed with: the input hardware's
    /// own (public #1207). After a switch to the saved device, the node's
    /// output format can still carry the output device's rate (44.1 kHz with
    /// the input at 48 kHz), and installTap then raises "format mismatch" and
    /// the mic never starts. `PCMConverter` resamples either way. The node's
    /// format stays the fallback when the hardware reports none.
    static func tapFormat(hardware: AVAudioFormat, node: AVAudioFormat) -> AVAudioFormat {
        hardware.sampleRate > 0 && hardware.channelCount > 0 ? hardware : node
    }

    public func stop() {
        guard running else { return }
        engine.inputNode.removeTap(onBus: 0)
        engine.stop()
        running = false
        if let tail = chunker.flush() { onChunk?(tail) }
    }

    /// Public so tests can feed generated buffers without a microphone.
    public func handle(_ buf: AVAudioPCMBuffer) {
        if converter == nil { converter = PCMConverter(from: buf.format) }
        guard let samples = converter?.convert(buf), !samples.isEmpty else { return }
        onLevel?(AudioLevel.level(samples))
        for c in chunker.push(samples) { onChunk?(c) }
    }
}

/// Watches whether PCM is still arriving while capture is active. Pure and
/// clock-injected so tests can drive stalls and recoveries without waiting.
/// Any PCM counts, including silence: only missing callbacks are a stall.
public struct MicrophoneAudioWatch: Equatable, Sendable {
    public static let defaultTimeout: TimeInterval = 2.0
    public let timeout: TimeInterval
    private var startedAt: TimeInterval?
    private var lastPCM: TimeInterval?
    private var warned = false

    public init(timeout: TimeInterval = Self.defaultTimeout) { self.timeout = timeout }

    public var isActive: Bool { startedAt != nil }

    public mutating func start(now: TimeInterval) {
        startedAt = now
        lastPCM = nil
        warned = false
    }

    public mutating func stop() {
        startedAt = nil
        lastPCM = nil
        warned = false
    }

    /// A PCM callback arrived. Returns true when this ends a stall that was
    /// already warned about, so the caller can clear the warning once.
    @discardableResult
    public mutating func pcm(now: TimeInterval) -> Bool {
        guard startedAt != nil else { return false }
        lastPCM = now
        let recovered = warned
        warned = false
        return recovered
    }

    /// While a warned stall goes on: seconds since the last PCM (or since
    /// capture started). nil when there is no warned stall.
    public func stalledFor(now: TimeInterval) -> TimeInterval? {
        guard let start = startedAt, warned else { return nil }
        return now - (lastPCM ?? start)
    }

    /// True once per stall, when no PCM arrived for `timeout` seconds since
    /// capture started or the last callback.
    public mutating func check(now: TimeInterval) -> Bool {
        guard let start = startedAt, !warned else { return false }
        guard now - (lastPCM ?? start) >= timeout else { return false }
        warned = true
        return true
    }
}

/// Reads and writes macOS default output volume (`0...1`) so push-to-talk audio
/// ducking (#1973) can be tested deterministically without touching Mac speakers.
public protocol SystemAudioVolumeControlling: AnyObject {
    func readOutputVolume() -> Float?
    @discardableResult func writeOutputVolume(_ volume: Float) -> Bool
}

/// CoreAudio default output virtual main volume controller (macOS).
public final class CoreAudioOutputVolumeControl: SystemAudioVolumeControlling {
    public init() {}

    private func defaultOutputDevice() -> AudioDeviceID? {
        var dev = AudioDeviceID(kAudioObjectUnknown)
        var size = UInt32(MemoryLayout<AudioDeviceID>.size)
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwarePropertyDefaultOutputDevice,
            mScope: kAudioObjectPropertyScopeGlobal,
            mElement: kAudioObjectPropertyElementMain
        )
        let status = AudioObjectGetPropertyData(AudioObjectID(kAudioObjectSystemObject), &addr, 0, nil, &size, &dev)
        guard status == noErr, dev != kAudioObjectUnknown else { return nil }
        return dev
    }

    public func readOutputVolume() -> Float? {
        guard let dev = defaultOutputDevice() else { return nil }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        guard AudioObjectHasProperty(dev, &addr) else { return nil }
        var volume: Float32 = 0
        var size = UInt32(MemoryLayout<Float32>.size)
        let status = AudioObjectGetPropertyData(dev, &addr, 0, nil, &size, &volume)
        return status == noErr ? Float(volume) : nil
    }

    @discardableResult
    public func writeOutputVolume(_ volume: Float) -> Bool {
        guard let dev = defaultOutputDevice() else { return false }
        var addr = AudioObjectPropertyAddress(
            mSelector: kAudioHardwareServiceDeviceProperty_VirtualMainVolume,
            mScope: kAudioDevicePropertyScopeOutput,
            mElement: kAudioObjectPropertyElementMain
        )
        var settable = DarwinBoolean(false)
        guard AudioObjectHasProperty(dev, &addr),
              AudioObjectIsPropertySettable(dev, &addr, &settable) == noErr,
              settable.boolValue else { return false }
        var clamped = Float32(min(1, max(0, volume)))
        let size = UInt32(MemoryLayout<Float32>.size)
        return AudioObjectSetPropertyData(dev, &addr, 0, nil, size, &clamped) == noErr
    }
}

/// Gently lowers system output audio while push-to-talk is held (#1973) so media
/// does not drown out the microphone, then restores the exact previous volume
/// unless the user manually adjusted volume in the meantime.
public final class PushToTalkAudioDucker {
    public var enabled: Bool
    public let duckRatio: Float
    public let minDuckedVolume: Float
    private let controller: SystemAudioVolumeControlling
    private let lock = NSLock()
    private var savedVolume: Float?
    private var appliedVolume: Float?

    public init(
        controller: SystemAudioVolumeControlling = CoreAudioOutputVolumeControl(),
        enabled: Bool = true,
        duckRatio: Float = 0.25,
        minDuckedVolume: Float = 0.05
    ) {
        self.controller = controller
        self.enabled = enabled
        self.duckRatio = min(1, max(0.05, duckRatio))
        self.minDuckedVolume = min(1, max(0, minDuckedVolume))
    }

    public var isDucked: Bool {
        lock.lock()
        defer { lock.unlock() }
        return savedVolume != nil
    }

    public func duck() {
        lock.lock()
        defer { lock.unlock() }
        guard enabled, savedVolume == nil else { return }
        guard let current = controller.readOutputVolume(), current > 0.001 else { return }
        let target = min(current, max(minDuckedVolume, current * duckRatio))
        guard target < current - 0.005 else { return }
        if controller.writeOutputVolume(target) {
            savedVolume = current
            appliedVolume = target
        }
    }

    public func restore() {
        lock.lock()
        let saved = savedVolume
        let applied = appliedVolume
        savedVolume = nil
        appliedVolume = nil
        lock.unlock()
        guard let saved else { return }
        if let applied, let now = controller.readOutputVolume(), abs(now - applied) > 0.05 {
            // User manually changed system volume while ducked: respect their new level.
            return
        }
        _ = controller.writeOutputVolume(saved)
    }

    deinit {
        restore()
    }
}

/// Latency and continuity counters for the 24 kHz streaming PCM playback buffer.
public struct PCM24kStreamTelemetry: Equatable, Sendable {
    public var bufferedMs: Double
    public var targetMs: Double
    public var jitterMs: Double
    public var flushCount: Int
    public var lastFlushMs: Double
    public var maxFlushMs: Double
    public var fallbackTransitions: Int
    public var suppressedEchoChunks: Int
    public var packetsReceived: Int
    public var packetsPlayed: Int
    public var packetsDropped: Int
    public var activeVoiceRoute: String

    public init(
        bufferedMs: Double = 0,
        targetMs: Double = 30,
        jitterMs: Double = 0,
        flushCount: Int = 0,
        lastFlushMs: Double = 0,
        maxFlushMs: Double = 0,
        fallbackTransitions: Int = 0,
        suppressedEchoChunks: Int = 0,
        packetsReceived: Int = 0,
        packetsPlayed: Int = 0,
        packetsDropped: Int = 0,
        activeVoiceRoute: String = "gemini-live-duplex-1"
    ) {
        self.bufferedMs = bufferedMs
        self.targetMs = targetMs
        self.jitterMs = jitterMs
        self.flushCount = flushCount
        self.lastFlushMs = lastFlushMs
        self.maxFlushMs = maxFlushMs
        self.fallbackTransitions = fallbackTransitions
        self.suppressedEchoChunks = suppressedEchoChunks
        self.packetsReceived = packetsReceived
        self.packetsPlayed = packetsPlayed
        self.packetsDropped = packetsDropped
        self.activeVoiceRoute = activeVoiceRoute
    }
}

/// Low-latency 24 kHz mono PCM16LE streaming jitter buffer for Live playback.
///
/// Tracks packet sequence order, adapts target depth inside 20-80 ms, suppresses
/// playback while full-duplex user VAD is active (echo guard), flushes queued
/// output in <20 ms on `audio_flush` / barge-in events, and records fallback
/// transitions (`gemini-live-duplex-1` -> local Whisper :18092 + Kokoro :18093).
public final class StreamingPCM24kBuffer: @unchecked Sendable {
    public static let sampleRate: Double = 24_000
    public static let bytesPerMs: Double = 48.0  // 24000 Hz * 2 bytes / 1000 ms
    public static let minTargetMs: Double = 20.0
    public static let maxTargetMs: Double = 80.0

    private struct Packet {
        let seq: UInt64
        let pcm: Data
        let durationMs: Double
    }

    private let lock = NSLock()
    private var queue: [Packet] = []
    private var nextAutoSeq: UInt64 = 1
    private var minAcceptedSeq: UInt64 = 0
    private var lastArrival: TimeInterval?
    private var lastDurationMs: Double = 20.0
    private var bufferedMsValue: Double = 0.0
    private var targetMsValue: Double
    private var jitterMsValue: Double = 0.0
    private var flushCountValue: Int = 0
    private var lastFlushMsValue: Double = 0.0
    private var maxFlushMsValue: Double = 0.0
    private var fallbackTransitionsValue: Int = 0
    private var suppressedEchoChunksValue: Int = 0
    private var packetsReceivedValue: Int = 0
    private var packetsPlayedValue: Int = 0
    private var packetsDroppedValue: Int = 0
    private var activeVoiceRouteValue: String = "gemini-live-duplex-1"
    private var userVADActiveValue: Bool = false

    /// Optional hardware flush callback (e.g. `VoicePlayer.flush()`).
    public var onFlush: (() -> Void)?

    public init(initialTargetMs: Double = 30.0, onFlush: (() -> Void)? = nil) {
        self.targetMsValue = min(Self.maxTargetMs, max(Self.minTargetMs, initialTargetMs))
        self.onFlush = onFlush
    }

    public var userVADActive: Bool {
        get { lock.withLock { userVADActiveValue } }
        set { lock.withLock { userVADActiveValue = newValue } }
    }

    /// Enqueue a 24 kHz PCM16LE chunk. Returns false if dropped (echo-suppressed, stale, or empty).
    @discardableResult
    public func enqueue(_ pcm: Data, seq: UInt64? = nil, now: TimeInterval = CFAbsoluteTimeGetCurrent()) -> Bool {
        guard !pcm.isEmpty else { return false }
        lock.lock()
        defer { lock.unlock() }
        if userVADActiveValue {
            suppressedEchoChunksValue += 1
            packetsDroppedValue += 1
            return false
        }
        let assigned: UInt64
        if let s = seq {
            assigned = s
            if s >= nextAutoSeq { nextAutoSeq = s + 1 }
        } else {
            assigned = nextAutoSeq
            nextAutoSeq += 1
        }
        if assigned <= minAcceptedSeq || queue.contains(where: { $0.seq == assigned }) {
            packetsDroppedValue += 1
            return false
        }
        let durMs = Double(pcm.count) / Self.bytesPerMs
        if let prev = lastArrival {
            let interMs = max(0.0, (now - prev) * 1000.0)
            let deviation = abs(interMs - lastDurationMs)
            jitterMsValue = jitterMsValue + (deviation - jitterMsValue) / 8.0
            let adapted = Self.minTargetMs + jitterMsValue * 1.5
            targetMsValue = min(Self.maxTargetMs, max(Self.minTargetMs, adapted))
        }
        lastArrival = now
        lastDurationMs = max(5.0, durMs)
        queue.append(Packet(seq: assigned, pcm: pcm, durationMs: durMs))
        queue.sort { $0.seq < $1.seq }
        bufferedMsValue += durMs
        packetsReceivedValue += 1
        return true
    }

    /// Drain ordered 24 kHz PCM chunks ready for playback.
    public func drainReady(force: Bool = false) -> [Data] {
        lock.lock()
        defer { lock.unlock() }
        guard !queue.isEmpty else { return [] }
        if !force && bufferedMsValue < targetMsValue { return [] }
        let out = queue.map(\.pcm)
        packetsPlayedValue += out.count
        queue.removeAll(keepingCapacity: true)
        bufferedMsValue = 0.0
        return out
    }

    /// Immediately flush queued 24 kHz playback on `audio_flush` / barge-in (<20 ms).
    @discardableResult
    public func flush(reason: String = "barge_in") -> Double {
        let t0 = CFAbsoluteTimeGetCurrent()
        let callback: (() -> Void)?
        lock.lock()
        let dropped = queue.count
        if let maxSeq = queue.map(\.seq).max() {
            minAcceptedSeq = max(minAcceptedSeq, maxSeq)
        }
        queue.removeAll(keepingCapacity: true)
        bufferedMsValue = 0.0
        lastArrival = nil
        flushCountValue += 1
        packetsDroppedValue += dropped
        callback = onFlush
        lock.unlock()

        callback?()
        let elapsedMs = max(0.0, (CFAbsoluteTimeGetCurrent() - t0) * 1000.0)
        lock.lock()
        lastFlushMsValue = elapsedMs
        maxFlushMsValue = max(maxFlushMsValue, elapsedMs)
        lock.unlock()
        return elapsedMs
    }

    /// Record an automatic voice route transition (e.g. cloud drop -> local Whisper :18092 + Kokoro :18093).
    public func recordFallbackTransition(to route: String = "local:whisper-18092+kokoro-18093") {
        lock.lock()
        fallbackTransitionsValue += 1
        activeVoiceRouteValue = route
        lock.unlock()
    }

    public var telemetry: PCM24kStreamTelemetry {
        lock.withLock {
            PCM24kStreamTelemetry(
                bufferedMs: (bufferedMsValue * 100).rounded() / 100,
                targetMs: (targetMsValue * 100).rounded() / 100,
                jitterMs: (jitterMsValue * 100).rounded() / 100,
                flushCount: flushCountValue,
                lastFlushMs: (lastFlushMsValue * 1000).rounded() / 1000,
                maxFlushMs: (maxFlushMsValue * 1000).rounded() / 1000,
                fallbackTransitions: fallbackTransitionsValue,
                suppressedEchoChunks: suppressedEchoChunksValue,
                packetsReceived: packetsReceivedValue,
                packetsPlayed: packetsPlayedValue,
                packetsDropped: packetsDroppedValue,
                activeVoiceRoute: activeVoiceRouteValue
            )
        }
    }
}
