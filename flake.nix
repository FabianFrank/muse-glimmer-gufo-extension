{
  description = "Muse Glimmer 1.5 for Gufo (pinned source-extension package)";
  inputs.gufo.url = "github:gufo-org/gufo/107c2c2f88de1d6c2a7df130b3b9b8edcbd6d816";
  outputs = { self, gufo }: {
    packages.x86_64-linux.default = gufo.packages.x86_64-linux.default.override {
      extensions = [ self.outPath ];
    };
  };
}
