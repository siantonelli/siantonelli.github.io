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

// flushSync draws the page right now: the browser needs the sections to be there
// when it looks for the target of a link like /#news.
const root = ReactDOM.createRoot(document.getElementById("app"));
ReactDOM.flushSync(() => root.render(<App />));
