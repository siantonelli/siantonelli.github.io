function App() {
  return (
    <div className="shell">
      <Hero />
      <News />
      <Publications />
      <GlobeSection />
      <Colophon />
    </div>
  );
}

ReactDOM.createRoot(document.getElementById("app")).render(<App />);
