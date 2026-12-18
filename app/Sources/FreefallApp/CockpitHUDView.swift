import FreefallClient
import FreefallCore
import SwiftUI

/// Lightweight observable state driving the cockpit engine + click-tier HUD
/// inside the popover and live telemetry surfaces.
final class CockpitHUDModel: ObservableObject {
    @Published var activeEngineName: String
    @Published var activeTier: ClickTier?
    @Published var tierLatenciesMs: [ClickTier: Int]
    @Published var measuredTiers: Set<ClickTier> = []

    init(profile: EngineProfile = .hybridAuto) {
        self.activeEngineName = profile.engineBadgeName
        self.tierLatenciesMs = Dictionary(
            uniqueKeysWithValues: ClickTier.allCases.map { ($0, $0.baselineLatencyMs) }
        )
    }

    /// Badges in fixed display order: CDP 4ms, JEV 38ms, AX 6ms, Vision 120ms
    /// (updating live as commands execute on each tier).
    var badges: [ClickTierBadge] {
        ClickTier.allCases.map { tier in
            ClickTierBadge(
                tier: tier,
                latencyMs: tierLatenciesMs[tier] ?? tier.baselineLatencyMs,
                isActive: activeTier == tier,
                measured: measuredTiers.contains(tier)
            )
        }
    }

    func apply(profile: EngineProfile, reportedProvider: String? = nil,
               reportedDecider: String? = nil, liveDetail: String? = nil) {
        let base = profile.engineBadgeName
        if let live = liveDetail?.trimmingCharacters(in: .whitespacesAndNewlines),
           !live.isEmpty, !live.lowercased().contains("error") {
            let voice = live.split(separator: "·").first.map { $0.trimmingCharacters(in: .whitespaces) } ?? live
            if let decider = Self.shortSpec(reportedDecider) {
                activeEngineName = "\(voice) + \(decider)"
                return
            }
        }
        if let decider = Self.shortSpec(reportedDecider),
           let provider = Self.shortSpec(reportedProvider) {
            activeEngineName = "\(base) · \(provider) / \(decider)"
            return
        }
        activeEngineName = base
    }

    func record(tier: ClickTier, latencyMs: Int) {
        activeTier = tier
        tierLatenciesMs[tier] = max(1, latencyMs)
        measuredTiers.insert(tier)
    }

    func recordCommand(via: String, latencyMs: Int? = nil) {
        guard let tier = ClickTier.from(via: via) else { return }
        activeTier = tier
        if let latencyMs {
            tierLatenciesMs[tier] = max(1, latencyMs)
            measuredTiers.insert(tier)
        }
    }

    func recordClock(via: String, dispatchMs: Double?) {
        guard let tier = ClickTier.from(via: via), let dispatchMs, dispatchMs.isFinite, dispatchMs > 0 else { return }
        record(tier: tier, latencyMs: Int(dispatchMs.rounded()))
    }

    private static func shortSpec(_ raw: String?) -> String? {
        guard let s = raw?.trimmingCharacters(in: .whitespacesAndNewlines), !s.isEmpty else { return nil }
        let tail = s.split(separator: ":").last.map(String.init) ?? s
        return tail.split(separator: "/").last.map(String.init) ?? tail
    }
}

/// Compact live cockpit HUD showing the active voice+decision engine name and
/// the four click-tier latency pills (`CDP 4ms`, `JEV 38ms`, `AX 6ms`, `Vision 120ms`).
struct CockpitStatusHUDView: View {
    @ObservedObject var hud: CockpitHUDModel

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Circle()
                    .fill(hud.activeTier == nil ? P.sky : P.landed)
                    .frame(width: 6, height: 6)
                Text(hud.activeEngineName)
                    .font(T.caption)
                    .foregroundStyle(P.ink)
                    .lineLimit(1)
                    .truncationMode(.tail)
                Spacer(minLength: 0)
            }
            HStack(spacing: 5) {
                ForEach(hud.badges) { badge in
                    Text(badge.text)
                        .font(.system(size: 10, weight: badge.isActive ? .semibold : .medium, design: .monospaced))
                        .foregroundStyle(badge.isActive ? P.canopy : P.ink2)
                        .lineLimit(1)
                        .padding(.horizontal, 6)
                        .padding(.vertical, 3)
                        .background(
                            Capsule().fill(badge.isActive ? P.canopySoft : P.surface)
                        )
                        .overlay(
                            Capsule().stroke(badge.isActive ? P.canopy.opacity(0.65) : P.hairline, lineWidth: 0.75)
                        )
                }
                Spacer(minLength: 0)
            }
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 7)
        .frame(maxWidth: .infinity, alignment: .leading)
        .background(RoundedRectangle(cornerRadius: Theme.Radius.card).fill(P.surfaceSunken))
        .overlay(RoundedRectangle(cornerRadius: Theme.Radius.card).stroke(P.hairline, lineWidth: 0.5))
        .accessibilityElement(children: .combine)
        .accessibilityLabel("Engine \(hud.activeEngineName), " + hud.badges.map(\.text).joined(separator: ", "))
    }
}

/// One-click Engine Profile picker for Settings > Models (#1902, #2067).
struct EngineProfilePickerView: View {
    @ObservedObject var state: AppState

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            LabeledContent("Engine profile") {
                Picker("", selection: Binding(
                    get: { state.engineProfile },
                    set: { state.selectEngineProfile($0) }
                )) {
                    ForEach(EngineProfile.allCases) { profile in
                        Text(profile.title).tag(profile)
                    }
                }
                .labelsHidden()
                .frame(width: 248)
            }
            Text(state.engineProfile.subtitle)
                .font(T.callout)
                .foregroundStyle(P.ink2)
                .fixedSize(horizontal: false, vertical: true)
            if state.engineProfile == .customOpenAICompatible {
                LabeledContent("Endpoint URL") {
                    TextField(EngineProfile.defaultCustomEndpointURL, text: $state.customEndpointURL)
                        .font(T.mono)
                        .textFieldStyle(.roundedBorder)
                        .frame(width: 248)
                        .onSubmit { state.applyCustomEndpointSettings() }
                }
                LabeledContent("API format") {
                    Picker("", selection: Binding(
                        get: { state.customEndpointFormat },
                        set: { format in
                            state.customEndpointFormat = format
                            state.applyCustomEndpointSettings()
                        }
                    )) {
                        ForEach(EngineProfile.CustomEndpointFormat.allCases) { format in
                            Text(format.title).tag(format)
                        }
                    }
                    .labelsHidden()
                    .frame(width: 248)
                }
                if EngineProfile.sanitizedEndpointURL(state.customEndpointURL) == nil {
                    Text("Enter an http:// or https:// endpoint URL without credentials.")
                        .font(T.caption)
                        .foregroundStyle(P.cutaway)
                }
            }
        }
    }
}
