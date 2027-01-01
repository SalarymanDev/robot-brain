Pod::Spec.new do |s|
  s.name           = 'RobotSenses'
  s.version        = '0.1.0'
  s.summary        = 'Local on-device senses for Robot Brain iOS Head: echo-cancelled audio, front camera, CoreMotion IMU'
  s.description    = s.summary
  s.author         = ''
  s.homepage       = 'https://github.com/SalarymanDev/robot-brain'
  s.license        = 'MIT'
  s.platforms      = { :ios => '16.4' }
  s.swift_version  = '5.9'
  s.source         = { git: '' }
  s.static_framework = true

  s.dependency 'ExpoModulesCore'

  s.pod_target_xcconfig = {
    'DEFINES_MODULE' => 'YES',
    'SWIFT_COMPILATION_MODE' => 'wholemodule'
  }
  s.source_files = "**/*.{h,m,swift}"
end
